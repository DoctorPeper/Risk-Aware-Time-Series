"""Dependence structure of the cross-series replication (reviewer 1, point 7).

The pooled sign test treats 84 series as 84 independent observations.  They are
not: 58 of them (69.0%) come from CESNET, so one network can carry the pooled
result on its own.  The reviewer asks for per-network results, an equal-network-
weighted estimate, leave-one-network-out, block resampling and a multiplicity
correction.  All of it is re-aggregation of per_series_effects.csv -- no model
is refitted, so nothing here can disagree with the published runs; it can only
reweight them.

What is reported, per contrast:

  pooled          the published statistic, recomputed as a check
  per network     sign test and median within each network, Benjamini-Hochberg
                  corrected across the four
  equal-weight    the mean of the four network medians, so CESNET counts once
                  rather than 58 times
  LONO            the pooled statistic with each network removed in turn
  cluster boot    network-level resampling (networks drawn with replacement),
                  which is the resampling scheme that matches the dependence
  stratified boot series resampled within network, network sizes preserved

Two small-sample floors, stated so they are not misread as null results:
the exact two-sided sign test cannot go below 2/2^n -- 0.125 at n = 4 networks,
0.0625 at n = 5.  A non-significant equal-weight test at n = 4 is therefore
uninformative about the effect; the interval and the four values are what
carry the information.

Usage
  python tools/analyze_dependence.py
  python tools/analyze_dependence.py --boot 20000 --out results/ext_full/dependence
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

CONTRASTS = [
    ("Delta gain (%)", "Delta-series (S2-S1), global MAE"),
    ("Delta shock gain (%)", "Delta-series (S2-S1), shock-only MAE"),
    ("Shock loss gain (%)", "Shock-aware loss (S3-S2), global MAE"),
    ("Shock loss shock gain (%)", "Shock-aware loss (S3-S2), shock-only MAE"),
    ("Head gain (%)", "Shock-probability head (S4-S3), global MAE"),
    ("Head shock gain (%)", "Shock-probability head (S4-S3), shock-only MAE"),
]


def bh(p):
    """Benjamini-Hochberg adjusted p-values, order preserved."""
    p = np.asarray(p, dtype=float)
    ok = ~np.isnan(p)
    q = np.full(p.shape, np.nan)
    v = p[ok]
    if v.size == 0:
        return q
    order = np.argsort(v)
    ranked = v[order] * v.size / (np.arange(v.size) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty_like(ranked)
    adj[order] = np.minimum(ranked, 1.0)
    q[ok] = adj
    return q


def sign_block(x):
    x = pd.Series(x).dropna()
    x = x[x != 0]
    n, k = len(x), int((x > 0).sum())
    out = dict(n=n, k=k, median=float(pd.Series(x).median()) if n else np.nan)
    out["sign_p"] = binomtest(k, n, 0.5).pvalue if n else np.nan
    try:
        out["wilcoxon_p"] = float(wilcoxon(x).pvalue) if n >= 6 else np.nan
    except Exception:
        out["wilcoxon_p"] = np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eff",
                    default="results/ext_full/crossseries/per_series_effects.csv")
    ap.add_argument("--out", default="results/ext_full/dependence")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    eff = pd.read_csv(a.eff)
    nets = sorted(eff.dataset.unique())
    sizes = eff.groupby("dataset").size()
    print("=" * 96)
    print("CROSS-SERIES DEPENDENCE STRUCTURE")
    print("=" * 96)
    print(f"series: {len(eff)}   networks: {len(nets)}")
    for d, n in sizes.sort_values(ascending=False).items():
        print(f"   {d:16s} {n:3d}  ({100 * n / len(eff):4.1f}%)")
    print(f"largest network carries {100 * sizes.max() / len(eff):.1f}% of the "
          f"series -- the pooled test is weighted accordingly")

    rng = np.random.default_rng(a.seed)
    per_net_rows, summary_rows, lono_rows = [], [], []

    for col, desc in CONTRASTS:
        if col not in eff.columns:
            continue
        print("\n" + "=" * 96)
        print(f"{desc}\n   column: {col}   (positive = the component helps)")
        print("=" * 96)

        pooled = sign_block(eff[col])
        print(f"  pooled            k/n {pooled['k']:3d}/{pooled['n']:3d}"
              f"   median {pooled['median']:+7.3f}%"
              f"   sign p {pooled['sign_p']:.4g}"
              f"   wilcoxon p {pooled['wilcoxon_p']:.4g}")

        # ---- per network, BH corrected across the four -------------------
        rows = []
        for d in nets:
            r = sign_block(eff.loc[eff.dataset == d, col])
            r.update(dataset=d, contrast=col)
            rows.append(r)
        pn = pd.DataFrame(rows)
        pn["sign_q_bh"] = bh(pn.sign_p)
        print("\n  per network (Benjamini-Hochberg across the four):")
        for _, r in pn.iterrows():
            star = "*" if r.sign_q_bh < 0.05 else " "
            print(f"    {r.dataset:16s} k/n {int(r.k):3d}/{int(r.n):3d}"
                  f"   median {r['median']:+7.3f}%"
                  f"   sign p {r.sign_p:.4g}   q {r.sign_q_bh:.4g} {star}")
        agree = int((pn['median'] > 0).sum())
        print(f"    networks with a positive median: {agree}/{len(pn)}")
        per_net_rows.append(pn)

        # ---- equal-network weighting -------------------------------------
        med = pn.set_index("dataset")["median"]
        eq = float(med.mean())
        eq_sign = binomtest(int((med > 0).sum()), len(med), 0.5).pvalue
        print(f"\n  equal-network weight   mean of network medians "
              f"{eq:+7.3f}%   (pooled median {pooled['median']:+7.3f}%)")
        print(f"                         sign test over {len(med)} networks "
              f"p = {eq_sign:.4g}  (exact floor at n={len(med)} is "
              f"{2 / 2 ** len(med):.4g}: not informative)")

        # ---- leave one network out ---------------------------------------
        print("\n  leave-one-network-out (pooled statistic without that network):")
        for d in nets:
            r = sign_block(eff.loc[eff.dataset != d, col])
            r.update(dropped=d, contrast=col)
            lono_rows.append(r)
            flip = "" if (r["median"] > 0) == (pooled["median"] > 0) else "  <- SIGN FLIPS"
            keep = "" if (r["sign_p"] < 0.05) == (pooled["sign_p"] < 0.05) \
                else "  <- SIGNIFICANCE CHANGES"
            print(f"    without {d:16s} k/n {r['k']:3d}/{r['n']:3d}"
                  f"   median {r['median']:+7.3f}%   sign p {r['sign_p']:.4g}"
                  f"{flip}{keep}")

        # ---- resampling ---------------------------------------------------
        by_net = {d: eff.loc[eff.dataset == d, col].dropna().to_numpy()
                  for d in nets}
        # cluster bootstrap: draw networks with replacement, equal weight
        cb = np.empty(a.boot)
        for b in range(a.boot):
            pick = rng.integers(0, len(nets), len(nets))
            cb[b] = np.mean([np.median(by_net[nets[i]]) for i in pick])
        # stratified bootstrap: resample series within network, sizes fixed
        sb = np.empty(a.boot)
        for b in range(a.boot):
            draws = [rng.choice(by_net[d], size=len(by_net[d]), replace=True)
                     for d in nets]
            sb[b] = np.median(np.concatenate(draws))
        cl, ch = np.percentile(cb, [2.5, 97.5])
        sl, sh = np.percentile(sb, [2.5, 97.5])
        print(f"\n  cluster bootstrap    (networks resampled, equal weight)"
              f"  {eq:+7.3f}%  95% CI [{cl:+.3f}, {ch:+.3f}]"
              f"   excludes 0: {cl > 0 or ch < 0}")
        print(f"  stratified bootstrap (series within network, sizes fixed)"
              f" {pooled['median']:+7.3f}%  95% CI [{sl:+.3f}, {sh:+.3f}]"
              f"   excludes 0: {sl > 0 or sh < 0}")

        summary_rows.append(dict(
            contrast=col, description=desc,
            pooled_k=pooled["k"], pooled_n=pooled["n"],
            pooled_median=pooled["median"], pooled_sign_p=pooled["sign_p"],
            pooled_wilcoxon_p=pooled["wilcoxon_p"],
            networks_positive=agree, n_networks=len(pn),
            equal_weight_median=eq,
            cluster_ci_lo=cl, cluster_ci_hi=ch, cluster_excludes_0=bool(cl > 0 or ch < 0),
            strat_ci_lo=sl, strat_ci_hi=sh, strat_excludes_0=bool(sl > 0 or sh < 0),
            lono_sign_flips=int(sum(
                (sign_block(eff.loc[eff.dataset != d, col])["median"] > 0)
                != (pooled["median"] > 0) for d in nets)),
        ))

    summ = pd.DataFrame(summary_rows)
    summ["pooled_sign_q_bh"] = bh(summ.pooled_sign_p)
    summ.to_csv(os.path.join(a.out, "dependence_summary.csv"), index=False)
    pd.concat(per_net_rows, ignore_index=True).to_csv(
        os.path.join(a.out, "dependence_per_network.csv"), index=False)
    pd.DataFrame(lono_rows).to_csv(
        os.path.join(a.out, "dependence_lono.csv"), index=False)

    print("\n" + "=" * 96)
    print("SUMMARY  (BH across the six contrasts' pooled sign tests)")
    print("=" * 96)
    print(summ[["contrast", "pooled_k", "pooled_n", "pooled_median",
                "pooled_sign_p", "pooled_sign_q_bh", "networks_positive",
                "equal_weight_median", "cluster_excludes_0",
                "strat_excludes_0", "lono_sign_flips"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nwrote {a.out}/dependence_summary.csv, dependence_per_network.csv, "
          f"dependence_lono.csv")


if __name__ == "__main__":
    main()
