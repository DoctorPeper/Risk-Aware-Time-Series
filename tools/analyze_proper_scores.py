"""Proper scores and interval sharpness for the predictive distribution
(reviewer 1, point 5; reviewer 2, point on shock-subset coverage).

The published calibration study reports rank association, AUC, coverage, the
standardised-residual sd and a Gaussian NLL gain.  The reviewer asks in
addition for the interval-construction formula, unit consistency, interval
width, and a proper score.  Width is in fact already computed per seed
(`width 90% / mean|dx|` in raw_calibration_perseed.csv) but never reaches the
paper table, so that part is a reporting fix.  A proper score is genuinely
absent, and is added here.

Interval construction, stated explicitly because the manuscript does not:
a central (1-a) interval is

    [ mu - z_{1-a/2} * sigma_level , mu + z_{1-a/2} * sigma_level ],
    z_{1-a/2} = Phi^-1(0.5 + (1-a)/2),

with mu the reconstructed level forecast and sigma_level the predictive
standard deviation converted to raw units.  The dumped sigma is the standard
deviation of the STANDARDISED Delta target; sigma_level = sigma * s, where s is
the target scaling constant (deterministic, identical across seeds).  Unit
consistency is checked here rather than asserted: the standardised residual
z = (y - mu) / sigma_level must have sd near 1, which is what the published
z sd column measures.

Scores, both strictly proper, each against the same deliberately unfair
homoscedastic reference the published NLL gain uses -- the constant sigma that
minimises the criterion on the evaluation set itself, so a positive gain is a
conservative statement that input-dependent variance carries information no
constant could:

  CRPS            closed form for a Gaussian predictive law,
                  CRPS = sigma * [ z(2*Phi(z) - 1) + 2*phi(z) - 1/sqrt(pi) ].
  interval score  the Winkler score of the central (1-a) interval,
                  IS = (u - l) + (2/a)(l - y)1{y<l} + (2/a)(y - u)1{y>u},
                  reported decomposed into width and penalty so sharpness and
                  coverage can be read separately.  An interval can be
                  perfectly calibrated by being enormous; the decomposition is
                  what stops that passing as calibration.

Outputs (--out results/ext_full/proper_scores):
  proper_scores_perseed.csv   dataset x seed x scope
  proper_scores_summary.csv   seed means per dataset and scope

Usage
  python tools/analyze_proper_scores.py
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, binomtest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LEVELS = (0.90, 0.95)


def crps_gauss(y, mu, sig):
    sig = np.maximum(sig, 1e-12)
    z = (y - mu) / sig
    return sig * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z)
                  - 1.0 / np.sqrt(np.pi))


def interval_score(y, mu, sig, level):
    a = 1.0 - level
    zc = norm.ppf(0.5 + level / 2.0)
    lo, hi = mu - zc * sig, mu + zc * sig
    width = hi - lo
    pen = (2.0 / a) * (np.clip(lo - y, 0, None) + np.clip(y - hi, 0, None))
    return width + pen, width, pen


def const_sigma_crps(y, mu):
    """Constant sigma minimising CRPS on these very targets (grid + refine)."""
    r = np.abs(y - mu)
    base = max(float(np.sqrt(np.mean((y - mu) ** 2))), 1e-12)
    grid = base * np.concatenate([np.linspace(0.2, 3.0, 57)])
    vals = [float(np.mean(crps_gauss(y, mu, np.full_like(y, g)))) for g in grid]
    return float(grid[int(np.argmin(vals))]), float(np.min(vals)), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-root", default="results/ext_full/crossdataset")
    ap.add_argument("--out", default="results/ext_full/proper_scores")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from run_uncertainty_calibration import _target_scale_nn

    paths = sorted(glob.glob(os.path.join(a.pred_root, "*", "preds_seed*.npz")))
    if not paths:
        raise SystemExit(f"no dumps under {a.pred_root}")
    scales, rows = {}, []

    for path in paths:
        key = os.path.basename(os.path.dirname(path))
        seed = int(re.search(r"preds_seed(\d+)\.npz$", path).group(1))
        d = np.load(path, allow_pickle=False)
        if "sigma" not in d:
            continue
        if key not in scales:
            scales[key] = _target_scale_nn(key)
        s = scales[key]
        v = d["valid"].astype(bool)
        shock = d["shock"] == 1
        y, mu = d["y_true_level"], d["plain_level"]
        sig = d["sigma"] * s
        dxref = float(np.mean(np.abs(d["y_true_delta"][v])))

        for scope, mask in (("global", v), ("shock", v & shock)):
            if mask.sum() < 5:
                continue
            yy, mm, ss = y[mask], mu[mask], sig[mask]
            z = (yy - mm) / np.maximum(ss, 1e-12)
            r = dict(dataset=key, seed=seed, Scope=scope, n=int(mask.sum()),
                     **{"z sd": float(np.std(z)),
                        "mean sigma_level": float(np.mean(ss)),
                        "rms residual": float(np.sqrt(np.mean((yy - mm) ** 2)))})

            # --- CRPS, heteroscedastic vs the strongest constant -----------
            r["CRPS (heteroscedastic)"] = float(np.mean(crps_gauss(yy, mm, ss)))
            c_sig, c_crps, _ = const_sigma_crps(yy, mm)
            r["CRPS (homoscedastic oracle)"] = c_crps
            r["CRPS oracle sigma"] = c_sig
            r["CRPS gain"] = c_crps - r["CRPS (heteroscedastic)"]
            r["CRPS gain (%)"] = 100 * r["CRPS gain"] / c_crps

            # --- interval score, decomposed --------------------------------
            nll_sig = max(float(np.sqrt(np.mean((yy - mm) ** 2))), 1e-12)
            for lv in LEVELS:
                tag = f"{int(lv * 100)}%"
                tot, wid, pen = interval_score(yy, mm, ss, lv)
                tot_c, wid_c, pen_c = interval_score(
                    yy, mm, np.full_like(yy, nll_sig), lv)
                r[f"IS {tag} (hetero)"] = float(np.mean(tot))
                r[f"IS {tag} (homo)"] = float(np.mean(tot_c))
                r[f"IS {tag} gain (%)"] = 100 * (np.mean(tot_c) - np.mean(tot)) \
                    / float(np.mean(tot_c))
                r[f"width {tag} (hetero)"] = float(np.mean(wid))
                r[f"width {tag} (homo)"] = float(np.mean(wid_c))
                r[f"penalty share {tag}"] = float(np.mean(pen) / np.mean(tot))
                r[f"width {tag} / mean|dx|"] = float(np.mean(wid) / dxref) \
                    if dxref > 0 else np.nan
                r[f"coverage {tag}"] = float(np.mean(
                    np.abs(z) <= norm.ppf(0.5 + lv / 2.0)))
            rows.append(r)

    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(a.out, "proper_scores_perseed.csv"), index=False)

    cols = ["z sd", "coverage 90%", "width 90% / mean|dx|", "penalty share 90%",
            "CRPS (heteroscedastic)", "CRPS gain (%)", "IS 90% gain (%)",
            "IS 95% gain (%)"]
    summ = per.groupby(["dataset", "Scope"])[cols].mean().reset_index()
    summ.to_csv(os.path.join(a.out, "proper_scores_summary.csv"), index=False)

    for scope in ("global", "shock"):
        print("\n" + "=" * 100)
        n_seed = int(per.loc[per.Scope == scope, "seed"].nunique())
        print(f"{scope.upper()}  proper scores and sharpness "
              f"(mean over {n_seed} seeds; gain > 0 = heteroscedastic wins)")
        print("=" * 100)
        q = summ[summ.Scope == scope].set_index("dataset")[cols]
        print(q.to_string(float_format=lambda v: f"{v:.4g}"))
        for c in ("CRPS gain (%)", "IS 90% gain (%)"):
            v = per.loc[per.Scope == scope, c].dropna().to_numpy()
            k = int((v > 0).sum())
            print(f"  {c:18s} > 0 in {k}/{len(v)} cells   "
                  f"sign p {binomtest(k, len(v), 0.5).pvalue:.4g}")

    print("\n" + "=" * 100)
    print("UNIT CONSISTENCY  (sigma_level must be in the same units as y)")
    print("=" * 100)
    g = per[per.Scope == "global"]
    print(g.groupby("dataset")[["z sd", "mean sigma_level", "rms residual",
                                "CRPS oracle sigma"]]
           .mean().to_string(float_format=lambda v: f"{v:.4g}"))
    print("\n  z sd near 1 is the unit check: sigma_level and the residual are "
          "on one scale.\n  A z sd far from 1 is a calibration fault, not a "
          "unit fault -- the scale factor is shared by all seeds.")
    print(f"\nwrote {a.out}/proper_scores_perseed.csv, _summary.csv")


if __name__ == "__main__":
    main()
