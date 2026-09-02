"""
Cross-series replication and heterogeneity analysis (extension, Study 2).

This is the study that answers the two questions the v1 manuscript left open,
and it answers them with roughly two orders of magnitude more evaluable shock
targets than v1 had.

**Question 1 -- does the finding replicate?**
    v1's cross-series check covered 12 links of one enterprise network and 170
    shock samples. Here every series in every benchmark that carries at least
    ``--min-shocks`` shock-labelled test targets is evaluated separately, and
    the result is reported as a replication count with an exact sign test, not
    as an average. A component that helps on sixty series and hurts on twenty
    is a conditional effect, and printing its mean would hide exactly the
    condition worth reporting.

**Question 2 -- what predicts where it helps?**
    Each series is described, before training, by scale-free statistics
    (``src.heterogeneity``). The realized gain is then regressed on those
    descriptors. The pre-specified hypothesis is that the Delta-series gain is
    largely *headroom*: it is big where the original-series model is worse than
    a no-change forecast, and small where that model already tracks the series.
    If that holds, the v1 result and the weak public-dataset results stop being
    in tension and become two points on one curve.

Per series the ladder is run with stages S1..S4. Because the ladder is
cumulative, a component's own effect is its stage minus the stage BEFORE it,
never minus a stage two steps back: S4 against S2 would attribute to the
shock-probability head whatever the adaptive shock-aware loss in S3 did, and
S3 and S4 pull in the same direction on shock-region error, so that mistake
would roughly double the head's apparent benefit. The three contrasts reported
here are therefore S2-S1 (representation), S3-S2 (shock-aware loss) and
S4-S3 (shock-probability head).

The heteroscedastic and risk stages are not run here -- they are inference-side
components analysed on the primary series in ``run_crossdataset.py``, and
training them on every series would multiply the cost without adding a
comparison.

Usage:
    python run_crossseries.py --datasets default --seeds 0,1,2,3,4 --min-shocks 10
"""
import argparse
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.datasets import expand, resolve, screen_series
from src.heterogeneity import (CORE_DESCRIPTORS, DESCRIPTORS, describe_series,
                               gain_regression, marginal_correlations,
                               per_dataset_spearman, within_dataset_pooled)
from src.pipeline import stage_ladder
from src.train_utils import get_device

STAGES = ("S1", "S2", "S3", "S4")


def collect(datasets, seeds, tau, device, out, min_shocks, max_series=None):
    per_seed, screens = [], []
    for key in datasets:
        spec = resolve(key)
        if not os.path.exists(spec.path):
            print(f"[{key}] SKIP - {spec.path} not found")
            continue
        scr = screen_series(spec, tau=tau, min_test_shocks=min_shocks)
        scr["dataset"] = key
        screens.append(scr)
        inc = scr[scr["Included"]]
        if max_series:
            inc = inc.head(max_series)
        print(f"\n[{key}] {len(inc)}/{len(scr)} series pass the "
              f">={min_shocks}-shock screen "
              f"({int(scr.TestShocks.sum())} shock targets in total)")
        for i, row in enumerate(inc.itertuples(), 1):
            t0 = time.time()
            for seed in seeds:
                df, _ = stage_ladder(spec, row.Region, row.Traffic, tau=tau,
                                     device=device, seed=seed, stages=STAGES)
                per_seed.append(df)
            print(f"  [{i}/{len(inc)}] {row.Region}/{row.Traffic} "
                  f"n_shock={row.TestShocks}  ({time.time() - t0:.0f}s)")
    if screens:
        pd.concat(screens, ignore_index=True).to_csv(
            os.path.join(out, "series_screening.csv"), index=False)
    if not per_seed:
        raise SystemExit("no series evaluated")
    raw = pd.concat(per_seed, ignore_index=True)
    raw.to_csv(os.path.join(out, "raw_crossseries_perseed.csv"), index=False)
    return raw


def per_series_effects(raw, tau, out):
    """Average over seeds within a series, then form the two contrasts."""
    keys = ["dataset", "label", "Region", "Traffic", "Window", "Stage"]
    vals = ["MAE", "RMSE", "MASE-1", "MASE-s", "Shock MAE", "Shock MASE-1",
            "N", "Shock N"]
    m = raw.groupby(keys, sort=False)[vals].mean().reset_index()
    piv = m.pivot_table(index=["dataset", "label", "Region", "Traffic", "Window"],
                        columns="Stage",
                        values=["MAE", "MASE-1", "Shock MAE", "N", "Shock N"])
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv = piv.reset_index()

    # Each component is measured against the stage immediately before it, so
    # the ladder's cumulative construction does not smear one component's
    # effect onto the next.
    for name, prev, cur in (("Delta", "S1", "S2"),
                            ("Shock loss", "S2", "S3"),
                            ("Head", "S3", "S4")):
        if f"MAE_{prev}" in piv and f"MAE_{cur}" in piv:
            piv[f"{name} gain (%)"] = ((piv[f"MAE_{prev}"] - piv[f"MAE_{cur}"])
                                       / piv[f"MAE_{prev}"] * 100)
            piv[f"{name} shock gain (%)"] = (
                (piv[f"Shock MAE_{prev}"] - piv[f"Shock MAE_{cur}"])
                / piv[f"Shock MAE_{prev}"] * 100)
    piv["S1 headroom (MASE-1)"] = piv["MASE-1_S1"]

    # pre-training descriptors, joined on the series key
    desc = pd.DataFrame([describe_series(r.dataset, r.Region, r.Traffic, tau=tau,
                                         W=int(r.Window))
                         for r in piv.itertuples()])
    drop = [c for c in desc.columns
            if c in piv.columns and c not in ("dataset", "Region", "Traffic")]
    desc = desc.drop(columns=drop)
    joined = piv.merge(desc, on=["dataset", "Region", "Traffic"], how="left")
    joined.to_csv(os.path.join(out, "per_series_effects.csv"), index=False)
    return joined


def replication_table(eff, out):
    """How often does each finding replicate, per dataset and overall?"""
    from scipy.stats import binomtest, wilcoxon

    rows = []
    contrasts = [("Delta gain (%)", "Delta-series (S2-S1), global MAE"),
                 ("Delta shock gain (%)", "Delta-series (S2-S1), shock-only MAE"),
                 ("Shock loss gain (%)", "Shock-aware loss (S3-S2), global MAE"),
                 ("Shock loss shock gain (%)",
                  "Shock-aware loss (S3-S2), shock-only MAE"),
                 ("Head gain (%)", "Shock-prob head (S4-S3), global MAE"),
                 ("Head shock gain (%)",
                  "Shock-prob head (S4-S3), shock-only MAE")]
    for col, name in contrasts:
        if col not in eff.columns:
            continue
        for key, sub in list(eff.groupby("dataset", sort=False)) + [("ALL", eff)]:
            v = sub[col].dropna().values
            if len(v) < 3:
                continue
            k = int((v > 0).sum())
            bt = binomtest(k, len(v), 0.5)
            try:
                wp = wilcoxon(v).pvalue
            except ValueError:
                wp = float("nan")
            rows.append({
                "Contrast": name, "dataset": key, "series": len(v),
                "Improves in k/n series": f"{k}/{len(v)}",
                "Sign-test p": bt.pvalue,
                "Median gain (%)": float(np.median(v)),
                "Mean gain (%)": float(np.mean(v)),
                "IQR (%)": float(np.percentile(v, 75) - np.percentile(v, 25)),
                "Wilcoxon p (gain != 0)": wp,
            })
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(out, "paper_ext_table_crossseries_replication.csv"),
               index=False)
    return tab


def heterogeneity_report(eff, out):
    """Marginal correlations, the pre-specified regression, and the within-
    dataset check that the pooled association is not a between-dataset artifact."""
    made = {}
    for target in ("Delta gain (%)", "Shock loss shock gain (%)",
                   "Head shock gain (%)"):
        if target not in eff.columns:
            continue
        tag = target.replace(" (%)", "").replace(" ", "_").lower()
        mc = marginal_correlations(eff, target)
        mc.to_csv(os.path.join(out, f"heterogeneity_marginal_{tag}.csv"), index=False)
        tab, info = gain_regression(eff, target)
        if len(tab):
            tab.to_csv(os.path.join(out, f"heterogeneity_regression_{tag}.csv"),
                       index=False)
            with open(os.path.join(out, f"heterogeneity_regression_{tag}.json"),
                      "w") as f:
                json.dump({k: (None if isinstance(v, float) and np.isnan(v) else v)
                           for k, v in info.items()}, f, indent=2)
        # reduced, pre-specified model: with ~38 series the seven-descriptor
        # fit is overfit and its coefficient ordering is not stable
        core, core_info = gain_regression(eff, target,
                                          descriptors=CORE_DESCRIPTORS)
        if len(core):
            core.to_csv(os.path.join(out, f"heterogeneity_core_{tag}.csv"),
                        index=False)

        # variance decomposition for every descriptor: is the pooled
        # association within datasets or only between them?
        dec = pd.DataFrame([r for r in
                            (within_dataset_pooled(eff, target, c)
                             for c in DESCRIPTORS)
                            if "within_rho" in r])
        if len(dec):
            dec = dec.sort_values("within_p")
            dec.to_csv(os.path.join(out,
                                    f"heterogeneity_decomposition_{tag}.csv"),
                       index=False)

        wd = per_dataset_spearman(eff, target, "S1 headroom (MASE-1)")
        wd.to_csv(os.path.join(out, f"heterogeneity_within_dataset_{tag}.csv"),
                  index=False)
        made[target] = (mc, tab, info, wd, core, core_info, dec)
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="default")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--min-shocks", type=int, default=10)
    ap.add_argument("--max-series", type=int, default=0,
                    help="cap the series per dataset (0 = no cap); the cap keeps "
                         "the highest-volume ones, so a reduced run is a "
                         "documented subset rather than an arbitrary sample")
    ap.add_argument("--out", default="results/crossseries")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    datasets = expand(args.datasets)
    os.makedirs(args.out, exist_ok=True)
    device = get_device()
    print(f"Device: {device} | datasets={datasets} | seeds={seeds} "
          f"| min_shocks={args.min_shocks}")
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(dict(datasets=datasets, seeds=seeds, tau=args.tau,
                       min_shocks=args.min_shocks,
                       max_series=args.max_series or None), f, indent=2)

    raw = collect(datasets, seeds, args.tau, device, args.out, args.min_shocks,
                  args.max_series or None)
    eff = per_series_effects(raw, args.tau, args.out)

    pd.set_option("display.width", 220)
    rep = replication_table(eff, args.out)
    print("\n" + "=" * 78)
    print("  CROSS-SERIES REPLICATION")
    print("=" * 78)
    print(rep.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    made = heterogeneity_report(eff, args.out)
    for target, (mc, tab, info, wd, core, core_info, dec) in made.items():
        print("\n" + "=" * 78)
        print(f"  WHAT PREDICTS: {target}")
        print("=" * 78)
        if len(mc):
            print("\n-- marginal Spearman correlations --")
            print(mc.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        else:
            print("\n-- too few series to compute marginal correlations --")
        if len(dec):
            print("\n-- within- vs between-dataset decomposition --")
            print(dec[["descriptor", "n_series", "pooled_rho", "pooled_p",
                       "within_rho", "within_p", "between_rho"]]
                  .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
            print("   within_rho is the powered test: it removes every "
                  "between-dataset difference and keeps only variation among "
                  "series sharing a source.")
        if len(core):
            print(f"\n-- pre-specified two-descriptor OLS "
                  f"(n={core_info['n']}, R2={core_info['R2']:.3f}) --")
            print(core.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        if len(tab):
            print(f"\n-- full seven-descriptor OLS "
                  f"(n={info['n']}, R2={info['R2']:.3f}) --")
            print(tab.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
            print("   NOTE: ~5 series per predictor. Reported for completeness; "
                  "the two-descriptor model above is the one to quote.")
        if len(wd):
            print("\n-- headroom association WITHIN each dataset --")
            print(wd.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
            print("   (a pooled correlation driven only by between-dataset "
                  "differences would not survive here)")

    print(f"\nDone. Artifacts in {args.out}")


if __name__ == "__main__":
    main()
