"""
Global Delta-series contrast on EVERY registered series (extension, Study 2b).

Why this exists
---------------
The cross-series study trains only the series that pass the >=10-shock screen,
because the shock-specific contrasts need a shock subset large enough to be
worth testing. The global-MAE contrast does not: it is computed over all valid
test targets and needs no shock at all. Reporting the global result over the
shock-eligible subset is therefore a choice that has to be either justified or
checked, and a reader is entitled to ask whether the screen selected the
series on which the representation happens to help.

This script checks it. It trains S1 and S2 on the series the screen EXCLUDED,
joins them with the eligible series already evaluated by run_crossseries.py,
and reports the global contrast three ways: on the eligible set, on the
excluded set, and on all registered series together. Only S1/S2 are trained,
because only the Delta-series representation contrast is at issue.

The excluded series are, by construction, the ones with few or no shock
targets. Their shock-region numbers would be meaningless and are not computed.

Usage:
    python run_global_all_series.py --datasets default --seeds 0,1,2,3,4 \
        --min-shocks 10 --eligible results/ext_full/crossseries \
        --out results/ext_full/global_all_series
"""
import os
import sys

# This file sits one level below the repository root, so the ``src``
# package is not importable when it is run directly. Adding the root
# here keeps the invocation identical to the paper's entry points
# (``python supplementary/<script>.py`` from the repository root)
# rather than requiring PYTHONPATH to be set by hand.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr, wilcoxon

from src.datasets import expand, resolve, screen_series
from src.heterogeneity import within_dataset_pooled

STAGES = ("S1", "S2")


def collect_excluded(datasets, seeds, tau, device, out, min_shocks):
    """Train S1/S2 on the series the shock screen leaves out."""
    from src.pipeline import stage_ladder

    rows, screens = [], []
    for key in datasets:
        spec = resolve(key)
        if not os.path.exists(spec.path):
            print(f"[{key}] SKIP - {spec.path} not found")
            continue
        scr = screen_series(spec, tau=tau, min_test_shocks=min_shocks)
        scr["dataset"] = key
        screens.append(scr)
        exc = scr[~scr["Included"]]
        print(f"\n[{key}] {len(exc)}/{len(scr)} series were EXCLUDED by the "
              f">={min_shocks}-shock screen; training S1/S2 on them")
        for i, row in enumerate(exc.itertuples(), 1):
            t0 = time.time()
            for seed in seeds:
                df, _ = stage_ladder(spec, row.Region, row.Traffic, tau=tau,
                                     device=device, seed=seed, stages=STAGES)
                rows.append(df)
            print(f"  [{i}/{len(exc)}] {row.Region}/{row.Traffic} "
                  f"n_shock={row.TestShocks}  ({time.time() - t0:.0f}s)")
    if screens:
        pd.concat(screens, ignore_index=True).to_csv(
            os.path.join(out, "series_screening_all.csv"), index=False)
    if not rows:
        raise SystemExit("no excluded series to evaluate")
    raw = pd.concat(rows, ignore_index=True)
    raw.to_csv(os.path.join(out, "raw_excluded_perseed.csv"), index=False)
    return raw


def per_series(raw):
    """Average over seeds within a series, then form the S2-S1 global contrast."""
    keys = ["dataset", "label", "Region", "Traffic", "Window", "Stage"]
    m = raw.groupby(keys, sort=False)[["MAE", "MASE-1"]].mean().reset_index()
    piv = m.pivot_table(index=["dataset", "label", "Region", "Traffic", "Window"],
                        columns="Stage", values=["MAE", "MASE-1"])
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    eff = piv.reset_index()
    eff["Delta gain (%)"] = ((eff["MAE_S1"] - eff["MAE_S2"])
                             / eff["MAE_S1"] * 100)
    eff["S1 headroom (MASE-1)"] = eff["MASE-1_S1"]
    return eff


def summarize(eff, label, rows):
    v = eff["Delta gain (%)"].dropna().values
    if len(v) < 3:
        return
    k = int((v > 0).sum())
    try:
        wp = wilcoxon(v).pvalue
    except ValueError:
        wp = float("nan")
    rows.append({"Population": label, "Series": len(v),
                 "Improves k/n": f"{k}/{len(v)}",
                 "Sign test p": binomtest(k, len(v), 0.5).pvalue,
                 "Median gain (%)": float(np.median(v)),
                 "Mean gain (%)": float(np.mean(v)),
                 "Wilcoxon p": wp})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="default")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--min-shocks", type=int, default=10)
    ap.add_argument("--eligible", default="results/ext_full/crossseries",
                    help="directory holding per_series_effects.csv for the "
                         "series that passed the screen")
    ap.add_argument("--out", default="results/ext_full/global_all_series")
    ap.add_argument("--reaggregate", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 220)
    raw_path = os.path.join(args.out, "raw_excluded_perseed.csv")

    if args.reaggregate:
        if not os.path.exists(raw_path):
            raise SystemExit(f"--reaggregate found no {raw_path}")
        raw = pd.read_csv(raw_path)
    else:
        from src.train_utils import get_device
        datasets = expand(args.datasets)
        seeds = [int(s) for s in args.seeds.split(",")]
        device = get_device()
        print(f"Device: {device} | datasets={datasets} | seeds={seeds} "
              f"| stages={STAGES}")
        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump(dict(datasets=datasets, seeds=seeds, tau=args.tau,
                           min_shocks=args.min_shocks, stages=list(STAGES),
                           eligible_source=args.eligible), f, indent=2)
        raw = collect_excluded(datasets, seeds, args.tau, device, args.out,
                               args.min_shocks)

    exc = per_series(raw)
    exc["Population"] = "excluded"
    elig = pd.read_csv(os.path.join(args.eligible, "per_series_effects.csv"))
    elig = elig[["dataset", "label", "Region", "Traffic", "Window",
                 "Delta gain (%)", "S1 headroom (MASE-1)"]].copy()
    elig["Population"] = "eligible"
    allser = pd.concat([elig, exc[elig.columns]], ignore_index=True)
    allser.to_csv(os.path.join(args.out, "per_series_global_all.csv"),
                  index=False)

    rows = []
    summarize(elig, f"Shock-eligible (>= {args.min_shocks} shock targets)", rows)
    summarize(exc, "Excluded by the shock screen", rows)
    summarize(allser, "All registered series", rows)
    for key, sub in allser.groupby("dataset", sort=False):
        summarize(sub, f"  all series, {key}", rows)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(args.out,
                            "paper_ext_table_global_all_series.csv"), index=False)

    fmt = lambda v: f"{v:.4g}"
    print("\n" + "=" * 78)
    print("  GLOBAL DELTA-SERIES CONTRAST: DOES THE SHOCK SCREEN SELECT IT?")
    print("=" * 78)
    print(tab.to_string(index=False, float_format=fmt))

    dec = []
    for name, frame in (("eligible", elig), ("all", allser)):
        r = within_dataset_pooled(frame, "Delta gain (%)",
                                  "S1 headroom (MASE-1)")
        if "within_rho" in r:
            r["population"] = name
            dec.append(r)
    if dec:
        dtab = pd.DataFrame(dec)[["population", "n_series", "pooled_rho",
                                  "pooled_p", "within_rho", "within_p",
                                  "between_rho"]]
        dtab.to_csv(os.path.join(args.out,
                                 "headroom_decomposition_all_series.csv"),
                    index=False)
        print("\n-- headroom vs global gain, eligible set vs all series --")
        print(dtab.to_string(index=False, float_format=fmt))

    print(f"\nDone. Artifacts in {args.out}")


if __name__ == "__main__":
    main()
