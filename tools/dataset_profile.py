"""
Profile every benchmark series under the paper's own labelling protocol.

Two things the extended study needs before any model is trained:

1. **Is a series evaluable at all?**  A shock-only analysis needs shock-labelled
   targets inside the chronological test period. The v1 manuscript reported ten
   of them on one series, and that small n is the single most cited weakness of
   the result. This script counts them for every candidate series, at every
   shock threshold, so series selection is a documented screening step rather
   than a choice made after seeing model results.

2. **How heterogeneous are the series?**  The claim under test in the extension
   is that the Delta-series representation generalizes. That claim is only
   informative if the benchmark actually spans different traffic regimes, so
   each series is described by scale-free statistics -- coefficient of
   variation, Delta kurtosis, lag-1 autocorrelation of the level and of the
   Delta -- that can later be regressed against the measured Delta-series gain.

The labelling protocol is identical to ``src/data_utils`` and
``run_experiments.prep``: first-order differences, statistics estimated on the
model-development period only, a chronological 80/20 split, and the target of a
window counted as a shock when its own Delta is labelled.

Usage:
    python tools/dataset_profile.py --out results/profile
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.datasets import (DATASETS, resolve, load_series,          # noqa: E402
                          series_list)
from src.data_utils import make_delta, shock_labels, windowize, chrono_split  # noqa: E402

TAUS = (1.5, 2.0, 2.5, 3.0)


def _train_fit_idx(n, ratio=0.8):
    return np.arange(int(n * ratio))


def _lag1(a):
    a = np.asarray(a, float)
    if len(a) < 3 or a.std() == 0:
        return np.nan
    return float(np.corrcoef(a[:-1], a[1:])[0, 1])


def _kurtosis(a):
    a = np.asarray(a, float)
    s = a.std()
    if s == 0:
        return np.nan
    return float(np.mean(((a - a.mean()) / s) ** 4) - 3.0)


def profile_series(x, W=7, taus=TAUS):
    """One row of descriptive and screening statistics for a single series."""
    out = {"N": len(x), "Mean": float(np.mean(x)),
           "Std": float(np.std(x)),
           "CV": float(np.std(x) / np.mean(x)) if np.mean(x) else np.nan,
           "Lag1 AC (level)": _lag1(x)}
    dx, _ = make_delta(x)
    fit = _train_fit_idx(len(dx))
    out.update({
        "Delta Std / Mean level": float(np.std(dx) / np.mean(x)) if np.mean(x) else np.nan,
        "Delta Kurtosis": _kurtosis(dx),
        "Lag1 AC (Delta)": _lag1(dx),
    })
    for tau in taus:
        s, _, _ = shock_labels(dx, tau=tau, two_sided=True, fit_idx=fit)
        _, _, sy = windowize(dx, s, W)
        tr, te = chrono_split(len(sy), 0.8)
        out[f"Shock rate tau={tau} (%)"] = float(s.mean() * 100)
        out[f"Test shocks tau={tau}"] = int(sy[te].sum())
    out["N test windows"] = int(len(te))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="all",
                    help="comma-separated dataset keys, or 'all'")
    ap.add_argument("--window", type=int, default=7)
    ap.add_argument("--out", default="results/profile")
    args = ap.parse_args()

    keys = list(DATASETS) if args.datasets == "all" \
        else [k.strip() for k in args.datasets.split(",")]
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for key in keys:
        spec = resolve(key)
        if not os.path.exists(spec.path):
            print(f"[{key}] SKIP - {spec.path} not found")
            continue
        pairs = series_list(spec, min_obs=60)
        print(f"\n[{key}] {spec.label}: {len(pairs)} series from {os.path.basename(spec.path)}")
        for region, traffic in pairs:
            # cleaned level series: measurement artifacts interpolated, and the
            # mask kept so the artifact load is reported alongside the profile
            x, _, art = load_series(spec, region, traffic, return_mask=True)
            r = {"dataset": key, "label": spec.label, "resolution": spec.resolution,
                 "unit": spec.unit, "Region": region, "Traffic": traffic,
                 "Artifacts interpolated": int(art.sum())}
            r.update(profile_series(x, W=args.window))
            rows.append(r)

    if not rows:
        raise SystemExit("no series profiled")
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(args.out, "series_profile.csv"), index=False)

    # ---- dataset-level summary (the manuscript's dataset table) -------------
    g = per.groupby(["dataset", "label", "resolution", "unit"], sort=False)
    summ = pd.DataFrame({
        "Series": g.size(),
        "Obs per series": g["N"].median().round(0).astype(int),
        "Test windows": g["N test windows"].median().round(0).astype(int),
        "Shock rate tau=2 (%)": g["Shock rate tau=2.0 (%)"].mean().round(2),
        "Test shocks tau=2 (median)": g["Test shocks tau=2.0"].median().round(1),
        "Test shocks tau=2 (total)": g["Test shocks tau=2.0"].sum(),
        "Series with >=5 test shocks": g["Test shocks tau=2.0"].apply(lambda s: int((s >= 5).sum())),
        "CV (median)": g["CV"].median().round(3),
        "Delta kurtosis (median)": g["Delta Kurtosis"].median().round(2),
        "Lag1 AC level (median)": g["Lag1 AC (level)"].median().round(3),
        "Lag1 AC Delta (median)": g["Lag1 AC (Delta)"].median().round(3),
        "Artifacts interpolated": g["Artifacts interpolated"].sum(),
    }).reset_index()
    summ.to_csv(os.path.join(args.out, "dataset_summary.csv"), index=False)

    # ---- threshold sensitivity of the evaluable-series count ---------------
    trows = []
    for tau in TAUS:
        for (ds, label, res, _), sub in per.groupby(
                ["dataset", "label", "resolution", "unit"], sort=False):
            c = sub[f"Test shocks tau={tau}"]
            trows.append(dict(dataset=ds, label=label, resolution=res, tau=tau,
                              series=len(sub), total_test_shocks=int(c.sum()),
                              median_test_shocks=float(c.median()),
                              series_ge5=int((c >= 5).sum()),
                              shock_rate=float(sub[f"Shock rate tau={tau} (%)"].mean())))
    thr = pd.DataFrame(trows)
    thr.to_csv(os.path.join(args.out, "threshold_screening.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\n" + "=" * 110)
    print("  DATASET SUMMARY")
    print("=" * 110)
    print(summ.to_string(index=False))
    print("\n" + "=" * 110)
    print("  EVALUABLE SERIES BY SHOCK THRESHOLD")
    print("=" * 110)
    print(thr.to_string(index=False))
    print(f"\nArtifacts in {args.out}")


if __name__ == "__main__":
    main()
