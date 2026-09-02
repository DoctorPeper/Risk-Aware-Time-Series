"""
Does the predicted uncertainty mean anything? (extension, Study 6)

Stage S5 replaces the point objective with a Gaussian heteroscedastic one, so
the model emits a predictive standard deviation ``sigma_t`` alongside the mean.
Everything downstream leans on it: risk-conditioned inference (S6) shrinks the
forecast toward no-change in proportion to ``sigma_t``, and the framework is
described as risk- and uncertainty-aware. Until now ``sigma_t`` was evaluated
only indirectly, through whether the rule it drives lowers an operational cost.
That is a weak test. A gating variable can improve a cost function by being
correlated with almost anything, and a reviewer who reads "uncertainty-aware"
in the title is entitled to ask the direct question instead: does the predicted
uncertainty actually track forecasting difficulty, and is the predictive
distribution calibrated?

Nothing is retrained. The ladder already dumped, per dataset and per seed, the
predicted mean, the predicted sigma, the ground truth, the shock labels and the
evaluation mask. This script only scores what is there.

What is measured
----------------
Discrimination -- does sigma rank hard targets above easy ones?
    ``rho(sigma_t, |y_t - mu_t|)``, Spearman and Pearson, globally and on the
    shock-only subset. The rank correlation is the primary quantity because it
    is invariant to the units sigma is expressed in and to any monotone
    miscalibration: it asks only whether the ordering is right, which is
    exactly what the S6 gate consumes.

    ``AUC(sigma; shock)`` -- the probability that a randomly chosen shock target
    is assigned a larger sigma than a randomly chosen normal one. This is the
    property S6 needs and the one its threshold rule implicitly assumes.

Calibration -- is the predictive distribution the right width?
    Standardized residuals ``z_t = (y_t - mu_t) / sigma_t``. Under a correct
    Gaussian predictive distribution ``sd(z) = 1``; below one the model is
    over-confident, above one under-confident. Central interval coverage at
    50/80/90/95/99% is the same statement read as a probability, and the
    calibration curve is it read across every level at once. The mean absolute
    gap between empirical and nominal coverage is reported as a single
    calibration error.

Sharpness -- is the width bought honestly?
    A model can be perfectly calibrated by predicting enormous intervals
    everywhere. Mean interval width, normalized by the mean absolute change in
    the series, is reported beside every coverage number so the two are read
    together.

Value of heteroscedasticity
    The Gaussian log-likelihood of the heteroscedastic predictions against a
    homoscedastic reference whose constant sigma is the one that MINIMIZES the
    same likelihood on the same targets. That reference is deliberately
    unfairly strong -- it is fitted on the evaluation set the heteroscedastic
    model is only tested on -- so a positive difference is a conservative
    statement that input-dependent variance carries information no constant
    could.

Units. The dumped sigma is the standard deviation of the STANDARDIZED
Delta-target, while the dumped mean and truth are in raw units; the raw-scale
sigma is recovered with the target scaling constant from ``src.pipeline.prep``,
which is deterministic and identical across seeds. Rank statistics are
unaffected by this and are computed either way as a cross-check.

Usage:
    python run_uncertainty_calibration.py \
        --pred-root results/ext_full/crossdataset \
        --out results/ext_full/calibration
"""
import argparse
import glob
import json
import os
import re
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.datasets import resolve

# Nominal central-interval levels. 90 and 95 are what a capacity planner would
# quote; the rest exist so the calibration curve has a shape rather than two
# points.
LEVELS = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99)
CURVE = tuple(np.round(np.arange(0.05, 1.00, 0.05), 2))


def _z(level):
    from scipy.stats import norm
    return float(norm.ppf(0.5 + level / 2.0))


def _target_scale_nn(key):
    """The same constant, rebuilt from the data alone.

    ``prep`` lives in ``src.pipeline``, which imports torch. This study needs no
    network at all -- it reads dumps -- so requiring a CUDA-capable install to
    convert one number would make the analysis harder to reproduce than the
    experiment it analyses. The construction below is the target branch of
    ``prep`` verbatim: one-step Delta, the same windowing, the same 80/20
    chronological split, the same 80/20 split of the development period, and the
    standard deviation of the fitting portion. ``target_scale`` checks the two
    against each other whenever torch is importable, so this copy cannot drift
    from the original silently.
    """
    from src.data_utils import chrono_split, windowize_h
    from src.datasets import load_series

    spec = resolve(key)
    x, _, _ = load_series(spec, None, None, return_mask=True)
    _, yw, _ = windowize_h(x[1:] - x[:-1], spec.main_window, 1)
    tr, _ = chrono_split(len(yw), 0.8)
    fit = tr[:int(len(tr) * 0.8)]
    return float(yw[fit].std() + 1e-8)


def target_scale(key, tau=2.0):
    """The standard deviation the Delta-target was divided by during training.

    ``prep`` is deterministic and seed-independent, and the cross-dataset ladder
    called it with the dataset's primary series and main window, so one call per
    dataset reproduces the constant every seed used. Where torch is available
    the value comes from ``prep`` itself and the torch-free reconstruction is
    checked against it; where it is not, the reconstruction stands alone.
    """
    ref = _target_scale_nn(key)
    try:
        from src.pipeline import prep
    except Exception:
        return ref
    spec = resolve(key)
    ctx = prep(spec, tau=tau, W=spec.main_window, use_delta=True)
    got = float(ctx["ytr_sd"])
    if abs(got - ref) > 1e-9 * max(1.0, abs(got)):
        raise SystemExit(
            f"[{key}] target scaling constant disagrees with src.pipeline.prep: "
            f"{ref!r} vs {got!r}. The reconstruction in this file has drifted "
            f"from the pipeline and every calibrated number below would be "
            f"wrong by that factor.")
    return got


def load_dumps(pred_root):
    found = []
    for path in sorted(glob.glob(os.path.join(pred_root, "*", "preds_seed*.npz"))):
        key = os.path.basename(os.path.dirname(path))
        m = re.search(r"preds_seed(\d+)\.npz$", path)
        d = np.load(path, allow_pickle=False)
        if "sigma" not in d or "plain_delta" not in d:
            print(f"  skip {path}: no heteroscedastic output in the dump "
                  f"(the ladder was run without stage S5)")
            continue
        found.append((key, int(m.group(1)), d))
    return found


# ------------------------------------------------------------------- statistics
def discrimination(sig, err, shock):
    """Does sigma order the targets by difficulty, and does it find shocks?"""
    from scipy.stats import mannwhitneyu, pearsonr, spearmanr

    out = {}
    if len(sig) >= 6 and np.std(sig) > 0 and np.std(err) > 0:
        rho, p = spearmanr(sig, err)
        r, pr = pearsonr(sig, err)
        out.update({"Spearman(sigma,|e|)": float(rho), "Spearman p": float(p),
                    "Pearson(sigma,|e|)": float(r), "Pearson p": float(pr)})
    sm = shock.astype(bool)
    if sm.any() and (~sm).any():
        a, b = sig[sm], sig[~sm]
        u = mannwhitneyu(a, b, alternative="two-sided")
        out.update({
            "sigma | shock": float(a.mean()),
            "sigma | normal": float(b.mean()),
            "sigma ratio (shock/normal)": float(a.mean() / b.mean())
            if b.mean() else np.nan,
            # U / (n1 n2) is exactly the probability that a random shock target
            # is given a larger sigma than a random normal one
            "AUC(sigma; shock)": float(u.statistic / (len(a) * len(b))),
            "AUC p": float(u.pvalue),
        })
    return out


def calibration(err_signed, sig_raw, scale_ref):
    """Width of the predictive distribution, at every level and in aggregate."""
    z = err_signed / np.where(sig_raw > 0, sig_raw, np.nan)
    z = z[np.isfinite(z)]
    out = {"z mean": float(np.mean(z)), "z sd": float(np.std(z, ddof=1)),
           "z |>1.96| (%)": float(np.mean(np.abs(z) > 1.96) * 100)}
    gaps = []
    for lv in LEVELS:
        cov = float(np.mean(np.abs(z) <= _z(lv)))
        out[f"coverage {int(lv * 100)}%"] = cov
        gaps.append(abs(cov - lv))
        if lv in (0.90, 0.95):
            # sharpness beside coverage: an interval is only as good as its
            # width, expressed here relative to the typical change in the series
            out[f"width {int(lv * 100)}% / mean|dx|"] = float(
                np.mean(2 * _z(lv) * sig_raw) / scale_ref) if scale_ref else np.nan
    out["mean |coverage - nominal|"] = float(np.mean(gaps))
    return out, z


def likelihood(err_signed, sig_raw):
    """Gaussian NLL against the best possible constant-variance reference."""
    v = sig_raw ** 2
    ok = np.isfinite(v) & (v > 0)
    e, v = err_signed[ok], v[ok]
    nll_h = float(np.mean(0.5 * (np.log(2 * np.pi * v) + e ** 2 / v)))
    # the constant sigma that minimizes the same NLL on the same targets is the
    # RMSE of the residuals -- an oracle the heteroscedastic model never saw
    s2 = float(np.mean(e ** 2))
    nll_c = float(0.5 * (np.log(2 * np.pi * s2) + 1.0)) if s2 > 0 else np.nan
    return {"NLL (heteroscedastic)": nll_h,
            "NLL (homoscedastic oracle)": nll_c,
            "NLL gain (nats/target)": nll_c - nll_h}


def curve_rows(z, key, seed, scope):
    rows = []
    for lv in CURVE:
        rows.append(dict(dataset=key, seed=seed, Scope=scope,
                         nominal=float(lv),
                         empirical=float(np.mean(np.abs(z) <= _z(float(lv))))))
    return rows


# ------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-root", default="results/crossdataset")
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--out", default="results/calibration")
    ap.add_argument("--no-rescale", action="store_true",
                    help="rank statistics only, no calibrated quantities")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dumps = load_dumps(args.pred_root)
    if not dumps:
        raise SystemExit(f"no S5 prediction dumps under {args.pred_root}. Run "
                         f"run_crossdataset.py with --blocks ladder first.")
    keys = sorted({k for k, _, _ in dumps})
    print(f"{len(dumps)} prediction dumps from {len(keys)} datasets: {keys}")

    scale = {}
    if not args.no_rescale:
        for k in keys:
            scale[k] = target_scale(k, args.tau)
            print(f"  [{k}] target scaling constant sd(dx_fit) = {scale[k]:.6g}")

    rows, curves = [], []
    for key, seed, d in dumps:
        spec = resolve(key)
        valid = d["valid"].astype(bool) if "valid" in d else \
            np.ones(len(d["sigma"]), bool)
        shock = (d["shock"] == 1)
        err_s = (d["y_true_delta"] - d["plain_delta"]).astype(float)
        sig_std = d["sigma"].astype(float)
        sig_raw = sig_std * scale.get(key, 1.0)
        # reference for interval width: the typical one-step change, i.e. the
        # no-change forecast's error, so "width 2.3x" reads as "the 90% band is
        # 2.3 times a typical move"
        scale_ref = float(np.mean(np.abs(d["y_true_delta"][valid])))

        for scope, mask in (("Global", valid),
                            ("Shock-only", valid & shock),
                            ("Normal-only", valid & ~shock)):
            if mask.sum() < 6:
                continue
            r = dict(dataset=key, label=spec.label, seed=seed, Scope=scope,
                     n=int(mask.sum()))
            r.update(discrimination(sig_raw[mask], np.abs(err_s[mask]),
                                    shock[mask]))
            if not args.no_rescale:
                cal, z = calibration(err_s[mask], sig_raw[mask], scale_ref)
                r.update(cal)
                r.update(likelihood(err_s[mask], sig_raw[mask]))
                curves += curve_rows(z, key, seed, scope)
            rows.append(r)

    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(args.out, "raw_calibration_perseed.csv"), index=False)
    if curves:
        cv = pd.DataFrame(curves)
        cv.to_csv(os.path.join(args.out, "calibration_curve_perseed.csv"),
                  index=False)
        cv.groupby(["dataset", "Scope", "nominal"], as_index=False)["empirical"]\
          .mean().to_csv(os.path.join(args.out, "calibration_curve.csv"),
                         index=False)

    # ---- aggregate over seeds, and count how often the sign holds -----------
    from scipy.stats import binomtest, wilcoxon

    num = [c for c in raw.columns
           if c not in ("dataset", "label", "seed", "Scope")]
    agg = raw.groupby(["dataset", "label", "Scope"], sort=False)[num]\
             .mean().reset_index()
    cons = []
    for (key, scope), q in raw.groupby(["dataset", "Scope"], sort=False):
        row = {"dataset": key, "Scope": scope, "seeds": len(q)}
        for c, better in (("Spearman(sigma,|e|)", 0.0),
                          ("AUC(sigma; shock)", 0.5),
                          ("NLL gain (nats/target)", 0.0)):
            if c not in q or q[c].isna().all():
                continue
            v = q[c].dropna().values
            k = int((v > better).sum())
            row[f"{c} > {better:g} in k/n"] = f"{k}/{len(v)}"
            row[f"{c} sign p"] = binomtest(k, len(v), 0.5).pvalue
            try:
                row[f"{c} Wilcoxon p"] = float(wilcoxon(v - better).pvalue)
            except ValueError:
                row[f"{c} Wilcoxon p"] = np.nan
        cons.append(row)
    consistency = pd.DataFrame(cons)
    agg.to_csv(os.path.join(args.out, "calibration_by_dataset.csv"), index=False)
    consistency.to_csv(os.path.join(args.out, "calibration_consistency.csv"),
                       index=False)

    # ---- the table the paper quotes ----------------------------------------
    want = ["dataset", "label", "Scope", "n", "Spearman(sigma,|e|)",
            "AUC(sigma; shock)", "sigma ratio (shock/normal)", "z sd",
            "coverage 90%", "coverage 95%", "mean |coverage - nominal|",
            "NLL gain (nats/target)"]
    paper = agg[[c for c in want if c in agg.columns]].copy()
    # n is identical across seeds (the evaluation mask and the shock labels are
    # properties of the series), so the seed mean is that integer; leaving it a
    # float prints "1.34e+03" in the paper table
    paper["n"] = paper["n"].round().astype(int)
    paper.to_csv(os.path.join(args.out,
                              "paper_ext_table_calibration.csv"), index=False)

    pd.set_option("display.width", 240)
    fmt = lambda v: f"{v:.4g}"
    print("\n" + "=" * 78)
    print("  DOES THE PREDICTED UNCERTAINTY TRACK DIFFICULTY?")
    print("=" * 78)
    print(paper.to_string(index=False, float_format=fmt))
    print("\n  Spearman(sigma,|e|) > 0 means larger predicted sigma goes with "
          "larger realized\n  error. AUC(sigma; shock) > 0.5 means sigma ranks "
          "shock targets above normal\n  ones -- the property risk-conditioned "
          "inference assumes. z sd < 1 is\n  over-confidence, > 1 "
          "under-confidence.")
    print("\n" + "=" * 78)
    print("  CONSISTENCY ACROSS SEEDS")
    print("=" * 78)
    print(consistency.to_string(index=False, float_format=fmt))

    summary = {
        "n_dumps": len(dumps), "datasets": keys,
        "target_scaling": scale,
        "global_spearman_mean": float(
            raw[raw.Scope == "Global"]["Spearman(sigma,|e|)"].mean()),
        "global_auc_mean": float(
            raw[raw.Scope == "Global"]["AUC(sigma; shock)"].mean())
        if "AUC(sigma; shock)" in raw else None,
    }
    with open(os.path.join(args.out, "calibration_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone. Artifacts in {args.out}")


if __name__ == "__main__":
    main()
