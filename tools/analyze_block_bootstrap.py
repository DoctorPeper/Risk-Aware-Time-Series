"""Reviewer 1 point 7 -- a temporally aligned block bootstrap over all series.

The pooled sign test over the 84 shock-eligible series assumes they are
independent. They are not. Measuring the sharing directly gave a median
pairwise shock correlation of 0.015-0.040 -- small, but accumulating over
CESNET's 1,653 pairs -- and a Kish effective count of about 41 rather than 84,
which moves the pooled p-value from 0.012 to 0.117. An effective-sample
correction is a patch on the test; this is the test the design actually calls
for.

The scheme. Within a network, series are aligned on a common calendar and
contiguous BLOCKS of that calendar are resampled with replacement (a moving
block bootstrap). Every series contributes whatever targets fall inside the
sampled blocks, so any dependence between series at the same moment is carried
along inside the block rather than destroyed by independent resampling.
Networks are resampled independently of each other, because they are separate
measurement systems with no shared events -- that is the one independence
assumption retained, and it is the one the design supports.

Why blocks of time rather than of series. Resampling series (the cluster
bootstrap already reported) answers "would this hold on another draw of
series from these networks". Resampling time answers "would this hold on
another stretch of traffic", which is the question a reader asking about
shared events is really asking. The two are reported side by side rather than
one standing in for the other.

Two statistics are bootstrapped, because the manuscript quotes both:
  * the equal-network-weighted mean Delta-series benefit, each network
    contributing once regardless of how many series it holds;
  * the fraction of series with a positive benefit -- the k/n the sign test
    reads -- whose null is 0.5.

Block length. There is no single right choice. The default is reported
alongside a sweep, and the conclusion should be stated for the sweep rather
than for one value; a result that survives only at one block length is not a
result. Blocks are measured in observations, so at H = 1 a block of 24 is one
day on the hourly networks and 24 days on the daily one -- the sweep is
reported per network for that reason.

Input is the dump tree from ``run_crossseries_dumps.py``. MAE is linear in the
per-target absolute errors, so errors are averaged over seeds BEFORE the
bootstrap; that is exactly equivalent to averaging per-seed MAE and costs one
pass instead of many.

Outputs (--out results/ext_full/block_bootstrap):
  bootstrap_summary.csv   per block length: point estimate, percentile CI and
                          the implied two-sided p-value, for both statistics
  per_series.csv          the observed per-series benefit, for reference
  per_network.csv         the observed per-network mean and sign count

Usage
  python tools/analyze_block_bootstrap.py --dumps results/ext_full/crossseries_dumps
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_BLOCKS = (1, 6, 12, 24, 48)


def screened_ids(tau, min_shocks):
    """The (dataset, region, traffic) keys that pass the released screen.

    The dump tree is not trusted to define the population. An earlier version
    of the dump runner wrote every series rather than the screened ones, and
    the resulting statistic silently covered 109 series instead of 84 --
    including series with zero shock targets. The screen is therefore applied
    here, from its own definition, whatever the tree happens to hold.
    """
    from src.datasets import expand, resolve, screen_series
    keep = set()
    for key in expand("default"):
        spec = resolve(key)
        if not os.path.exists(spec.path):
            continue
        scr = screen_series(spec, tau=tau, min_test_shocks=min_shocks)
        for r in scr[scr["Included"]].itertuples():
            keep.add((key, str(r.Region), str(r.Traffic)))
    return keep


def load(dump_root, keep=None):
    """Per-series absolute errors on a per-network calendar.

    Returns, per dataset: E1 and E2 of shape (n_series, T) holding the mean
    absolute error of the level and Delta models at each calendar position,
    and a boolean mask of shape (n_series, T) marking where a series has a
    scored target at all. Positions with no target are never counted.
    """
    out = {}
    paths = sorted(glob.glob(os.path.join(dump_root, "dumps", "*", "*",
                                          "preds_seed*.npz")))
    if not paths:
        raise SystemExit(f"no dumps under {dump_root}/dumps/ -- run "
                         f"run_crossseries_dumps.py first")
    acc = {}
    skipped = 0
    for p in paths:
        with np.load(p, allow_pickle=True) as z:
            if "s1_level" not in z or "s2_level" not in z:
                continue
            key = str(z["dataset"])
            sid = (str(z["region"]), str(z["traffic"]))
            if keep is not None and (key, sid[0], sid[1]) not in keep:
                skipped += 1
                continue
            valid = np.asarray(z["valid"], bool)
            y = np.asarray(z["y_true_level"], float)
            e1 = np.abs(y - np.asarray(z["s1_level"], float))
            e2 = np.abs(y - np.asarray(z["s2_level"], float))
            dates = np.asarray(z["dates"])
            shock = np.asarray(z["shock"], bool)
        d = acc.setdefault(key, {})
        s = d.setdefault(sid, dict(dates=[], e1=[], e2=[], valid=[], shock=[]))
        s["dates"].append(dates)
        s["e1"].append(e1)
        s["e2"].append(e2)
        s["valid"].append(valid)
        s["shock"].append(shock)

    for key, series in acc.items():
        # one calendar per network, from the union of its series' targets
        axis = np.unique(np.concatenate([s["dates"][0] for s in series.values()]))
        pos = {d: i for i, d in enumerate(axis)}
        n, T = len(series), len(axis)
        E1 = np.zeros((n, T))
        E2 = np.zeros((n, T))
        Mk = np.zeros((n, T), bool)
        Sk = np.zeros((n, T), bool)
        ids = []
        for i, (sid, s) in enumerate(sorted(series.items())):
            # seeds share one target set, so the dates of the first dump index
            # them all; errors are averaged over seeds here (MAE is linear)
            dts = s["dates"][0]
            idx = np.fromiter((pos[d] for d in dts), int, len(dts))
            v = np.logical_and.reduce(s["valid"])
            E1[i, idx] = np.mean(s["e1"], axis=0)
            E2[i, idx] = np.mean(s["e2"], axis=0)
            Mk[i, idx] = v
            Sk[i, idx] = s["shock"][0] & v
            ids.append(sid)
        out[key] = dict(E1=E1, E2=E2, mask=Mk, shock=Sk, ids=ids, axis=axis)
    if keep is not None:
        print(f"screen: {sum(len(d['ids']) for d in out.values())} series kept, "
              f"{skipped} dump files skipped as outside the screened set")
    return out


def benefit(E1, E2, mask, weights=None):
    """Per-series Delta-series benefit on a (possibly resampled) column set.

    The benefit is (MAE_level - MAE_delta) / MAE_level, the definition the
    manuscript uses. Series with no counted target return NaN and are dropped
    by the caller rather than silently treated as zero.
    """
    w = np.ones(mask.shape[1]) if weights is None else weights
    wm = mask * w
    denom = wm.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        m1 = (E1 * wm).sum(axis=1) / denom
        m2 = (E2 * wm).sum(axis=1) / denom
        b = (m1 - m2) / m1
    b[(denom <= 0) | ~np.isfinite(m1) | (m1 <= 0)] = np.nan
    return b


def statistics(per_net, agg="median"):
    """Equal-network-weighted benefit and the positive fraction.

    ``agg`` picks how series are summarised within a network before the four
    networks are averaged. The manuscript quotes the equal-weight MEDIAN
    (+3.99% for the global Delta-series contrast), because the per-series gain
    distribution is right-skewed and a few large gains pull the mean up; the
    mean of per-network means is +8.01% on the same series. Both are reported
    so the bootstrap interval can be read against the figure the paper
    actually states.
    """
    f = np.median if agg == "median" else np.mean
    vals, pos, tot = [], 0, 0
    for b in per_net:
        ok = np.isfinite(b)
        if not ok.any():
            continue
        vals.append(float(f(b[ok])))
        pos += int((b[ok] > 0).sum())
        tot += int(ok.sum())
    if not vals or tot == 0:
        return np.nan, np.nan
    return float(np.mean(vals)), pos / tot


def block_weights(T, L, rng):
    """Moving block bootstrap: how many times each calendar position is drawn.

    Blocks start uniformly in [0, T) and wrap, so every position has the same
    chance of appearing -- a non-wrapping scheme under-samples the ends, which
    on a chronological test split means under-sampling the most recent
    traffic.
    """
    k = int(np.ceil(T / L))
    starts = rng.integers(0, T, size=k)
    idx = (starts[:, None] + np.arange(L)[None, :]).ravel() % T
    return np.bincount(idx, minlength=T).astype(float)


def run(data, blocks, reps, scope, seed, agg="median"):
    rng = np.random.default_rng(seed)
    obs_net = []
    for key in sorted(data):
        d = data[key]
        m = d["shock"] if scope == "shock" else d["mask"]
        obs_net.append(benefit(d["E1"], d["E2"], m))
    obs_mean, obs_frac = statistics(obs_net, agg)

    rows = []
    for L in blocks:
        bm, bf = [], []
        for _ in range(reps):
            per_net = []
            for key in sorted(data):
                d = data[key]
                m = d["shock"] if scope == "shock" else d["mask"]
                w = block_weights(m.shape[1], L, rng)
                per_net.append(benefit(d["E1"], d["E2"], m, w))
            mu, fr = statistics(per_net, agg)
            bm.append(mu)
            bf.append(fr)
        bm = np.asarray(bm, float)
        bf = np.asarray(bf, float)
        bm = bm[np.isfinite(bm)]
        bf = bf[np.isfinite(bf)]
        if len(bm) < 2 or len(bf) < 2:
            continue
        # Two-sided percentile p-value: the mass on the far side of the null,
        # doubled and floored at 1/reps, because a bootstrap cannot resolve a
        # p-value finer than one replicate.
        p_mean = 2 * min((bm <= 0).mean(), (bm >= 0).mean())
        p_frac = 2 * min((bf <= 0.5).mean(), (bf >= 0.5).mean())
        rows.append(dict(
            scope=scope, aggregator=agg, block=L, reps=len(bm),
            mean_benefit_pct=100 * obs_mean,
            mean_ci_lo=100 * float(np.percentile(bm, 2.5)),
            mean_ci_hi=100 * float(np.percentile(bm, 97.5)),
            mean_p=float(max(p_mean, 1.0 / len(bm))),
            positive_fraction=obs_frac,
            frac_ci_lo=float(np.percentile(bf, 2.5)),
            frac_ci_hi=float(np.percentile(bf, 97.5)),
            frac_p=float(max(p_frac, 1.0 / len(bf)))))
    return pd.DataFrame(rows), obs_net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", default="results/ext_full/crossseries_dumps")
    ap.add_argument("--out", default="results/ext_full/block_bootstrap")
    ap.add_argument("--blocks", default=",".join(str(b) for b in DEFAULT_BLOCKS),
                    help="block lengths in observations; the conclusion should "
                         "be stated for the sweep, not for one value")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--min-shocks", type=int, default=10)
    ap.add_argument("--expect-series", type=int, default=84,
                    help="the released screened count; a mismatch stops the "
                         "run, because a statistic over the wrong population "
                         "is not comparable to anything in the paper. Pass 0 "
                         "to disable.")
    ap.add_argument("--no-screen", action="store_true",
                    help="use every series in the dump tree. For diagnostics "
                         "only -- the paper's population is the screened one.")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    blocks = [int(v) for v in a.blocks.split(",")]
    keep = None if a.no_screen else screened_ids(a.tau, a.min_shocks)
    data = load(a.dumps, keep)
    print("loaded: " + ", ".join(f"{k} {len(d['ids'])} series, "
                                 f"T={len(d['axis'])}"
                                 for k, d in sorted(data.items())))
    n_series = sum(len(d["ids"]) for d in data.values())
    if a.expect_series and not a.no_screen and n_series != a.expect_series:
        raise SystemExit(
            f"{n_series} series after screening, expected {a.expect_series}. "
            f"Either the dump tree is incomplete or the screen moved; both "
            f"make the statistic incomparable to the published one.")

    frames, per_series = [], []
    for scope in ("global", "shock"):
        for agg in ("median", "mean"):
            df, obs_net = run(data, blocks, a.reps, scope, a.seed, agg)
            frames.append(df)
            if agg != "median":
                continue
            for key, b in zip(sorted(data), obs_net):
                for sid, v in zip(data[key]["ids"], b):
                    per_series.append(dict(dataset=key, region=sid[0],
                                           traffic=sid[1], scope=scope,
                                           benefit=float(v)))

    res = pd.concat(frames, ignore_index=True)
    res.to_csv(os.path.join(a.out, "bootstrap_summary.csv"), index=False)
    ps = pd.DataFrame(per_series)
    ps.to_csv(os.path.join(a.out, "per_series.csv"), index=False)
    pn = (ps.dropna(subset=["benefit"]).groupby(["dataset", "scope"])
            .agg(n=("benefit", "size"),
                 mean_pct=("benefit", lambda s: 100 * s.mean()),
                 n_positive=("benefit", lambda s: int((s > 0).sum())))
            .reset_index())
    pn.to_csv(os.path.join(a.out, "per_network.csv"), index=False)

    print("\n== observed, per network ==")
    print(pn.round(3).to_string(index=False))

    print("\n== temporally aligned block bootstrap "
          "(blocks of time, networks independent) ==")
    for _, r in res.iterrows():
        print(f"  {r['scope']:7s} {r['aggregator']:6s} L={int(r.block):3d}  "
              f"stat {r.mean_benefit_pct:+6.2f}% "
              f"[{r.mean_ci_lo:+6.2f},{r.mean_ci_hi:+6.2f}] p={r.mean_p:.4f}   "
              f"k/n {r.positive_fraction:.3f} "
              f"[{r.frac_ci_lo:.3f},{r.frac_ci_hi:.3f}] p={r.frac_p:.4f}")

    print("\n  Read the sweep, not one row: a result that holds only at one "
          "block length is not a result.")
    print(f"\nwrote {a.out}/bootstrap_summary.csv, per_series.csv, "
          f"per_network.csv")


if __name__ == "__main__":
    main()
