"""
Multi-horizon evaluation (extension, Study 5).

Every result in Studies 1-4 is one-step-ahead. That is the setting the v1
manuscript used, and it is the setting in which the Delta-series
reformulation is most obviously favoured: at H = 1 the last observed level is
an excellent forecast of the next one, so "predict the change" starts from a
strong base. A capacity planner does not ask for the next five minutes. The
question this study answers is whether the paper's three findings -- the
conditional Delta-series gain, the headroom rule that predicts it, and the
shock-loss trade-off -- survive when the forecast is pushed out to six and
twenty-four steps.

WHAT CHANGES WITH H, AND WHAT DOES NOT
--------------------------------------
Changes (``src.pipeline.prep``):

* the task is DIRECT H-step-ahead. One model per horizon, predicting the
  target at t+H from a window ending at t. Recursive rollout was rejected
  because it confounds the representation question with error accumulation:
  a Delta-series model rolled forward H times accumulates H predicted changes
  and would lose to a level model for a reason that has nothing to do with the
  representation.
* the Delta-series target becomes the H-step change d^H_t = x_t - x_{t-H},
  reconstructed as x_{t+H} = x_t + d^H_{t+H}. The base is still the last
  OBSERVED level, never a forecast of it, so the reformulation means at H = 24
  what it means at H = 1.
* the input window ends H steps before the target, so no observation from
  inside the forecast horizon reaches the model.
* the MASE-1 denominator becomes the H-step naive forecast. Headroom therefore
  keeps its meaning at every horizon -- "how far the level model falls short of
  persistence at the horizon it is being asked about" -- which is what makes
  the headroom rule testable across H rather than only within H = 1.

Does not change:

* the shock definition. A shock is a property of the traffic (Eq. 4, on the
  one-step difference), not of the forecasting task. Redefining it per horizon
  would change the evaluation subset along with the task and make the horizons
  incomparable; here the same events are scored at every H.
* everything else: split, seeds, standardization, artifact masking, the
  cumulative ladder and its preceding-stage reference rule.

At H = 1 the construction reduces exactly to the one used in Studies 1-4;
``tools/check_horizon_equivalence.py`` asserts this array by array on every
dataset and window, so the one-step column of every table below is the same
experiment as the corresponding table in Study 1, not a re-implementation of
it.

Usage:
    python run_horizon.py --datasets default --horizons 1,6,24 \
        --seeds 0,1,2,3,4 --cs-seeds 0,1,2 --out results/ext_full/horizon
    python run_horizon.py --reaggregate --out results/ext_full/horizon
"""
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
from src.heterogeneity import per_dataset_spearman, within_dataset_pooled
from src.stats_utils import report_table

# Same exclusion as run_crossdataset.py, for the same reason: NLinear's
# original-series configuration already performs the reformulation, so its
# Delta row compares double differencing against differencing.
REFORMULATING_ARCHS = ("NLinear",)

LADDER_METRICS = ["MAE", "RMSE", "MASE-1", "MASE-s", "Shock MAE", "Shock MASE-1"]
SERIES_STAGES = ("S1", "S2")


# ------------------------------------------------------------------ execution
def run(datasets, horizons, seeds, cs_seeds, tau, device, out, blocks,
        min_shocks, max_series):
    from src.pipeline import arch_grid, stage_ladder

    ladder_rows, arch_rows, series_rows = [], [], []
    for key in datasets:
        spec = resolve(key)
        if not os.path.exists(spec.path):
            print(f"[{key}] SKIP - {spec.path} not found")
            continue
        W = spec.main_window
        print("\n" + "=" * 78)
        print(f"  {key}  ({spec.label}, primary {spec.primary[0]}/"
              f"{spec.primary[1]}, W={W})")
        print("=" * 78)

        scr = None
        if "series" in blocks:
            scr = screen_series(spec, tau=tau, min_test_shocks=min_shocks)
            inc = scr[scr["Included"]]
            if max_series:
                inc = inc.head(max_series)

        for H in horizons:
            t0 = time.time()
            if "ladder" in blocks:
                for seed in seeds:
                    df, _ = stage_ladder(spec, tau=tau, device=device,
                                         seed=seed, W=W, horizon=H)
                    ladder_rows.append(df)
            if "arch" in blocks:
                for seed in seeds:
                    arch_rows.append(arch_grid(spec, tau=tau, device=device,
                                               seed=seed, windows=(W,),
                                               horizon=H))
            print(f"  H={H:>2}: primary series done in "
                  f"{time.time() - t0:.0f}s")

            if "series" in blocks:
                t1 = time.time()
                for i, row in enumerate(inc.itertuples(), 1):
                    for seed in cs_seeds:
                        df, _ = stage_ladder(spec, row.Region, row.Traffic,
                                             tau=tau, device=device, seed=seed,
                                             W=W, stages=SERIES_STAGES,
                                             horizon=H)
                        series_rows.append(df)
                    if i % 10 == 0 or i == len(inc):
                        print(f"        series {i}/{len(inc)} "
                              f"({time.time() - t1:.0f}s)")

    def dump(rows, name):
        if not rows:
            return None
        df = pd.concat(rows, ignore_index=True)
        df.to_csv(os.path.join(out, name), index=False)
        return df

    return (dump(ladder_rows, "raw_horizon_ladder_perseed.csv"),
            dump(arch_rows, "raw_horizon_arch_perseed.csv"),
            dump(series_rows, "raw_horizon_series_perseed.csv"))


# ------------------------------------------------------------------ summaries
def summarize_arch(arch, out):
    """Delta-vs-original by dataset and horizon, pooled over architectures."""
    g = (arch.groupby(["dataset", "horizon", "Model", "Input Type", "seed"],
                      sort=False)[["MAE", "MASE-1", "MASE-s", "Shock MAE"]]
              .mean().reset_index())
    piv = g.pivot_table(index=["dataset", "horizon", "Model", "seed"],
                        columns="Input Type",
                        values=["MAE", "MASE-1", "Shock MAE"])
    piv.columns = [f"{a} | {b}" for a, b in piv.columns]
    piv = piv.reset_index()
    for m in ("MAE", "MASE-1", "Shock MAE"):
        o, d = f"{m} | Original-series", f"{m} | Delta-series"
        if o in piv.columns and d in piv.columns:
            piv[f"{m} reduction (%)"] = (piv[o] - piv[d]) / piv[o] * 100
    piv.to_csv(os.path.join(out, "raw_horizon_delta_effect.csv"), index=False)

    pooled = piv[~piv.Model.isin(REFORMULATING_ARCHS)]
    if not len(pooled):
        pooled = piv
    red = [c for c in pooled.columns if c.endswith("reduction (%)")]
    per = (pooled.groupby(["dataset", "horizon", "seed"], sort=False)[red]
                 .mean().reset_index())
    tab = report_table(per, ["dataset", "horizon"], red)
    win = (pooled.assign(win=pooled["MAE reduction (%)"] > 0)
                 .groupby(["dataset", "horizon"])["win"].agg(["sum", "count"]))
    tab["Delta better in k/n (model x seed)"] = [
        f"{int(win.loc[(r.dataset, r.horizon), 'sum'])}/"
        f"{int(win.loc[(r.dataset, r.horizon), 'count'])}"
        for r in tab.itertuples()]
    tab.to_csv(os.path.join(out, "paper_ext_table_horizon_delta.csv"),
               index=False)

    # headroom of the level model at each horizon, and the realized gain:
    # the between-architecture version of the headroom test, per horizon
    hr = (piv.groupby(["dataset", "horizon", "Model"], sort=False)
             .agg(headroom=("MASE-1 | Original-series", "mean"),
                  gain=("MAE reduction (%)", "mean")).reset_index())
    hr = hr[~hr.Model.isin(REFORMULATING_ARCHS)]
    hr.to_csv(os.path.join(out, "horizon_arch_headroom_cells.csv"), index=False)
    rows = []
    for H, sub in hr.groupby("horizon"):
        dm = sub.copy()
        for c in ("headroom", "gain"):
            dm[c] = dm[c] - dm.groupby("dataset")[c].transform("mean")
        rho, p = spearmanr(dm["headroom"], dm["gain"])
        rows.append(dict(horizon=H, cells=len(sub),
                         networks=sub.dataset.nunique(),
                         spearman_within=float(rho), p=float(p)))
    ah = pd.DataFrame(rows)
    ah.to_csv(os.path.join(out, "horizon_arch_headroom_pooled.csv"), index=False)
    return tab, ah


def summarize_ladder(ladder, out):
    """Stage table per horizon, and replication of each stage across networks."""
    tab = report_table(ladder, ["dataset", "horizon", "Stage", "Configuration"],
                       LADDER_METRICS)
    tab.to_csv(os.path.join(out, "paper_ext_table_horizon_ladder.csv"),
               index=False)

    order = ["S1", "S2", "S3", "S4", "S5", "S6"]
    mean = (ladder.groupby(["dataset", "horizon", "Stage"], sort=False)
                  [["MAE", "Shock MAE"]].mean().reset_index())
    rows = []
    for metric in ("MAE", "Shock MAE"):
        piv = mean.pivot_table(index=["dataset", "horizon"], columns="Stage",
                               values=metric)
        for cur, prev in zip(order[1:], order[:-1]):
            if cur not in piv.columns or prev not in piv.columns:
                continue
            for H, sub in piv.groupby(level="horizon"):
                d = ((sub[prev] - sub[cur]) / sub[prev] * 100).dropna()
                if not len(d):
                    continue
                k = int((d > 0).sum())
                rows.append({
                    "Metric": metric, "horizon": H, "Stage": cur,
                    "Reference": prev, "Datasets": len(d),
                    "Improves k/n": f"{k}/{len(d)}",
                    "Sign test p": binomtest(k, len(d), 0.5).pvalue,
                    "Mean rel. change (%)": float(d.mean())})
    rep = pd.DataFrame(rows)
    rep.to_csv(os.path.join(out, "paper_ext_table_horizon_replication.csv"),
               index=False)
    return tab, rep


def summarize_series(series, out):
    """Per-series Delta effect at each horizon: counts, sign tests, headroom."""
    keys = ["dataset", "label", "Region", "Traffic", "Window", "horizon", "Stage"]
    m = (series.groupby(keys, sort=False)[["MAE", "MASE-1", "Shock MAE"]]
               .mean().reset_index())
    piv = m.pivot_table(index=["dataset", "label", "Region", "Traffic",
                              "Window", "horizon"],
                        columns="Stage", values=["MAE", "MASE-1", "Shock MAE"])
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    eff = piv.reset_index()
    eff["Delta gain (%)"] = (eff["MAE_S1"] - eff["MAE_S2"]) / eff["MAE_S1"] * 100
    eff["Delta shock gain (%)"] = ((eff["Shock MAE_S1"] - eff["Shock MAE_S2"])
                                   / eff["Shock MAE_S1"] * 100)
    eff["S1 headroom (MASE-1)"] = eff["MASE-1_S1"]
    eff.to_csv(os.path.join(out, "horizon_per_series_effects.csv"), index=False)

    rows = []
    for col, name in (("Delta gain (%)", "Delta-series (S2-S1), global MAE"),
                      ("Delta shock gain (%)",
                       "Delta-series (S2-S1), shock-only MAE")):
        for H, sub_h in eff.groupby("horizon"):
            for key, sub in (list(sub_h.groupby("dataset", sort=False))
                             + [("ALL", sub_h)]):
                v = sub[col].dropna().values
                if len(v) < 3:
                    continue
                k = int((v > 0).sum())
                try:
                    wp = wilcoxon(v).pvalue
                except ValueError:
                    wp = float("nan")
                rows.append({"Contrast": name, "horizon": H, "dataset": key,
                             "series": len(v),
                             "Improves k/n": f"{k}/{len(v)}",
                             "Sign test p": binomtest(k, len(v), 0.5).pvalue,
                             "Median gain (%)": float(np.median(v)),
                             "Wilcoxon p": wp})
    rep = pd.DataFrame(rows)
    rep.to_csv(os.path.join(out, "paper_ext_table_horizon_series.csv"),
               index=False)

    dec, per_ds = [], []
    for H, sub in eff.groupby("horizon"):
        r = within_dataset_pooled(sub, "Delta gain (%)", "S1 headroom (MASE-1)")
        if "within_rho" in r:
            r["horizon"] = H
            dec.append(r)
        w = per_dataset_spearman(sub, "Delta gain (%)", "S1 headroom (MASE-1)")
        if len(w):
            w = w.copy()
            w["horizon"] = H
            per_ds.append(w)
    dec = pd.DataFrame(dec)
    if len(dec):
        cols = ["horizon", "n_series", "pooled_rho", "pooled_p", "within_rho",
                "within_p", "between_rho"]
        dec = dec[[c for c in cols if c in dec.columns]]
        dec.to_csv(os.path.join(out, "paper_ext_table_horizon_headroom.csv"),
                   index=False)
    if per_ds:
        pd.concat(per_ds, ignore_index=True).to_csv(
            os.path.join(out, "horizon_headroom_per_dataset.csv"), index=False)
    return rep, dec


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="default")
    ap.add_argument("--horizons", default="1,6,24")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--cs-seeds", default="0,1,2")
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--min-shocks", type=int, default=10)
    ap.add_argument("--max-series", type=int, default=0)
    ap.add_argument("--blocks", default="ladder,arch,series")
    ap.add_argument("--out", default="results/horizon")
    ap.add_argument("--reaggregate", action="store_true",
                    help="rebuild every summary from the raw per-seed CSVs; "
                         "trains nothing and needs no GPU stack")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    horizons = [int(h) for h in args.horizons.split(",")]
    blocks = tuple(b.strip() for b in args.blocks.split(",") if b.strip())
    pd.set_option("display.width", 220)

    if args.reaggregate:
        def read(name):
            p = os.path.join(args.out, name)
            return pd.read_csv(p) if os.path.exists(p) else None
        ladder = read("raw_horizon_ladder_perseed.csv")
        arch = read("raw_horizon_arch_perseed.csv")
        series = read("raw_horizon_series_perseed.csv")
        if ladder is None and arch is None and series is None:
            raise SystemExit(f"--reaggregate found no raw CSV in {args.out}")
    else:
        from src.train_utils import get_device
        datasets = expand(args.datasets)
        seeds = [int(s) for s in args.seeds.split(",")]
        cs_seeds = [int(s) for s in args.cs_seeds.split(",")]
        device = get_device()
        print(f"Device: {device} | datasets={datasets} | horizons={horizons} "
              f"| seeds={seeds} | cs_seeds={cs_seeds} | blocks={blocks}")
        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump(dict(datasets=datasets, horizons=horizons, seeds=seeds,
                           cs_seeds=cs_seeds, tau=args.tau, blocks=list(blocks),
                           min_shocks=args.min_shocks,
                           max_series=args.max_series or None), f, indent=2)
        ladder, arch, series = run(datasets, horizons, seeds, cs_seeds,
                                   args.tau, device, args.out, blocks,
                                   args.min_shocks, args.max_series or None)

    fmt = lambda v: f"{v:.4g}"
    if arch is not None:
        tab, ah = summarize_arch(arch, args.out)
        print("\n" + "=" * 78)
        print("  DELTA-SERIES EFFECT BY DATASET AND HORIZON")
        print("=" * 78)
        print(tab.to_string(index=False))
        print("\n-- headroom vs gain ACROSS ARCHITECTURES, per horizon "
              "(network mean removed) --")
        print(ah.to_string(index=False, float_format=fmt))
    if ladder is not None:
        tab, rep = summarize_ladder(ladder, args.out)
        print("\n" + "=" * 78)
        print("  COMPONENT LADDER BY HORIZON")
        print("=" * 78)
        print(tab.to_string(index=False))
        print("\n-- replication across networks, each stage vs the one before --")
        print(rep.to_string(index=False, float_format=fmt))
    if series is not None:
        rep, dec = summarize_series(series, args.out)
        print("\n" + "=" * 78)
        print("  PER-SERIES DELTA EFFECT BY HORIZON")
        print("=" * 78)
        print(rep.to_string(index=False, float_format=fmt))
        if len(dec):
            print("\n-- headroom vs gain ACROSS SERIES, per horizon --")
            print(dec.to_string(index=False, float_format=fmt))
            print("   within_rho is the powered test; it removes every "
                  "between-network difference.")

    print(f"\nDone. Artifacts in {args.out}")


if __name__ == "__main__":
    main()
