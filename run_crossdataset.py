"""
Cross-dataset evaluation of the risk-aware framework (extension, Study 1).

The v1 manuscript established its findings on one enterprise backbone dataset.
This driver re-runs the two comparisons those findings rest on -- the
original-series vs Delta-series accuracy comparison, and the incremental
component ladder S1..S6 -- on every dataset in the benchmark, under a paired
seed design, and then asks the question v1 could not:

    does each finding replicate, and where it does not, what property of the
    data predicts that?

Design notes that matter for how the output should be read
----------------------------------------------------------
* **Paired everywhere.** Within a dataset, every configuration sees the same
  seed list and, because ``src.pipeline.prep`` derives the evaluation mask from
  the Delta-series artifact flags regardless of the input representation, the
  same test targets. Differences are therefore attributable to the
  configuration and not to initialization, batch order, or which samples each
  configuration happened to be scored on.

* **Scale-free by default.** MAE is reported because it is what the manuscript
  quotes, but every cross-dataset statement is made on MASE and on relative
  reduction. Averaging raw MAE across datasets whose volumes differ by four
  orders of magnitude would report the largest dataset and call it a mean.

* **Replication is counted, not averaged.** A component that helps on three
  datasets and hurts on one is not "a 12% average improvement"; it is a result
  that replicated three times out of four. The cross-dataset summary reports
  the direction per dataset, an exact sign test over datasets, and the paired
  within-dataset test, and leaves the pooled mean as a secondary number.

Usage
-----
    python run_crossdataset.py --datasets default --seeds 0,1,2,3,4,5,6,7,8,9
    python run_crossdataset.py --datasets kospo_daily --blocks ladder --seeds 0,1,2
"""
import argparse
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src import metrics as M
from src.datasets import DATASETS, expand, resolve, screen_series
from src.stats_utils import paired_compare, report_table

# torch and everything that imports it are pulled in lazily. --reaggregate
# rebuilds every summary from the per-seed CSVs and trains nothing, so it must
# run on a machine with no GPU stack installed.

LADDER_METRICS = ["MAE", "RMSE", "MASE-1", "MASE-s", "Shock MAE", "Shock MASE-1"]

# Architectures whose ORIGINAL-series configuration already performs the
# Delta-series reformulation, and which therefore cannot appear in a pooled
# "original vs Delta" average.
#
# NLinear predicts x_t + f(x - x_t): it forecasts a change and reconstructs the
# level. Feeding it a Delta-series input differences an already-differenced
# window, so its two rows compare double-differencing against differencing --
# a different question from the one the pooled table asks, and one that pushes
# the average toward zero for reasons that have nothing to do with whether the
# reformulation helps. It is reported on its own instead, where its
# original-series row is exactly the control the representation claim needs.
#
# DLinear is NOT excluded: it decomposes the window into trend and remainder
# and maps each to the level, so its original-series configuration forecasts a
# level and the contrast means what the table says it means.
REFORMULATING_ARCHS = ("NLinear",)


# ------------------------------------------------------------------ execution
def run(datasets, seeds, tau, device, out, blocks, windows=None):
    from src.pipeline import arch_grid, stage_ladder
    arch_rows, ladder_rows, pred_meta = [], [], []
    for key in datasets:
        spec = resolve(key)
        if not os.path.exists(spec.path):
            print(f"[{key}] SKIP - {spec.path} not found")
            continue
        print(f"\n{'=' * 78}\n  {key}  ({spec.label}, primary "
              f"{spec.primary[0]}/{spec.primary[1]}, W={spec.main_window})\n{'=' * 78}")
        sub = os.path.join(out, key)
        os.makedirs(sub, exist_ok=True)
        screen_series(spec, tau=tau).to_csv(
            os.path.join(sub, "series_screening.csv"), index=False)

        for seed in seeds:
            t0 = time.time()
            if "arch" in blocks:
                d = arch_grid(spec, tau=tau, device=device, seed=seed,
                              windows=windows)
                arch_rows.append(d)
            if "ladder" in blocks:
                d, preds = stage_ladder(spec, tau=tau, device=device, seed=seed)
                ladder_rows.append(d)
                np.savez(os.path.join(sub, f"preds_seed{seed}.npz"),
                         **{k: v for k, v in preds.items()})
                pred_meta.append(dict(dataset=key, seed=seed,
                                      path=os.path.join(sub, f"preds_seed{seed}.npz")))
            print(f"  seed {seed}: {time.time() - t0:.0f}s")

    arch = pd.concat(arch_rows, ignore_index=True) if arch_rows else None
    ladder = pd.concat(ladder_rows, ignore_index=True) if ladder_rows else None
    if arch is not None:
        arch.to_csv(os.path.join(out, "raw_arch_perseed.csv"), index=False)
    if ladder is not None:
        ladder.to_csv(os.path.join(out, "raw_ladder_perseed.csv"), index=False)
    if pred_meta:
        pd.DataFrame(pred_meta).to_csv(os.path.join(out, "prediction_dumps.csv"),
                                       index=False)
    return arch, ladder


# ---------------------------------------------------------------- aggregation
def _delta_pivot(arch):
    """Per dataset/model/seed: the two input types side by side, plus deltas."""
    g = (arch.groupby(["dataset", "Model", "Input Type", "seed"], sort=False)
             [["MAE", "RMSE", "MASE-1", "MASE-s", "Shock MAE"]].mean().reset_index())
    piv = g.pivot_table(index=["dataset", "Model", "seed"], columns="Input Type",
                        values=["MAE", "MASE-1", "MASE-s", "Shock MAE"])
    piv.columns = [f"{a} | {b}" for a, b in piv.columns]
    piv = piv.reset_index()
    for m in ("MAE", "MASE-1", "MASE-s", "Shock MAE"):
        o, d = f"{m} | Original-series", f"{m} | Delta-series"
        if o in piv.columns and d in piv.columns:
            piv[f"{m} reduction (%)"] = (piv[o] - piv[d]) / piv[o] * 100
    return piv


def summarize_arch(arch, out):
    """Original-series vs Delta-series, per dataset and per architecture.

    The pooled per-dataset average excludes the architectures in
    REFORMULATING_ARCHS; see the note there. They are written to their own
    table, because for those the ORIGINAL-series row is the quantity of
    interest -- it is a one-layer implementation of the reformulation, and its
    distance from the Delta-series recurrent models is the cleanest measure of
    how much the reformulation rather than the network is doing.
    """
    # average over window sizes WITHIN a seed, then aggregate over seeds: the
    # window grid is a nuisance factor here, not a unit of replication
    g = (arch.groupby(["dataset", "Model", "Input Type", "seed"], sort=False)
             [["MAE", "RMSE", "MASE-1", "MASE-s", "Shock MAE"]].mean().reset_index())
    piv = g.pivot_table(index=["dataset", "Model", "seed"], columns="Input Type",
                        values=["MAE", "MASE-1", "MASE-s", "Shock MAE"])
    piv.columns = [f"{a} | {b}" for a, b in piv.columns]
    piv = piv.reset_index()
    for m in ("MAE", "MASE-1", "MASE-s", "Shock MAE"):
        o, d = f"{m} | Original-series", f"{m} | Delta-series"
        if o in piv.columns and d in piv.columns:
            piv[f"{m} reduction (%)"] = (piv[o] - piv[d]) / piv[o] * 100
    piv.to_csv(os.path.join(out, "raw_delta_effect_perseed.csv"), index=False)

    cols = [c for c in piv.columns if "|" in c or c.endswith("reduction (%)")]
    tab = report_table(piv, ["dataset", "Model"], cols)
    tab.to_csv(os.path.join(out, "table_delta_effect_by_model.csv"), index=False)

    # the architectures that already reformulate: reported, never pooled
    ctrl = piv[piv.Model.isin(REFORMULATING_ARCHS)]
    if len(ctrl):
        report_table(ctrl, ["dataset", "Model"], cols).to_csv(
            os.path.join(out, "paper_ext_table_reformulating_control.csv"),
            index=False)
    pooled = piv[~piv.Model.isin(REFORMULATING_ARCHS)]
    if not len(pooled):
        pooled = piv

    # one row per dataset: the headline number, pooled over architectures
    per_ds = (pooled.groupby(["dataset", "seed"], sort=False)
                    [[c for c in pooled.columns if c.endswith("reduction (%)")]
                     + [c for c in pooled.columns if "|" in c]].mean().reset_index())
    ds_tab = report_table(per_ds, ["dataset"],
                          [c for c in per_ds.columns if c not in ("dataset", "seed")])

    # replication: on how many architectures x seeds did Delta actually win?
    win = (pooled.assign(win=pooled["MAE reduction (%)"] > 0)
                 .groupby("dataset")["win"].agg(["sum", "count"]))
    ds_tab["Delta better in k/n (model x seed)"] = [
        f"{int(r['sum'])}/{int(r['count'])}" for _, r in win.loc[ds_tab.dataset].iterrows()]
    ds_tab["Architectures pooled"] = ", ".join(
        sorted(pooled.Model.unique()))
    ds_tab.to_csv(os.path.join(out, "paper_ext_table_delta_by_dataset.csv"), index=False)
    return tab, ds_tab, piv


def summarize_ladder(ladder, out):
    """Stage-by-stage table per dataset, plus paired tests against S2."""
    tab = report_table(ladder, ["dataset", "Stage", "Configuration"], LADDER_METRICS)
    tab.to_csv(os.path.join(out, "paper_ext_table_ladder.csv"), index=False)

    tests = []
    for key, sub in ladder.groupby("dataset", sort=False):
        if sub["seed"].nunique() < 2:
            continue
        for base in ("S1", "S2"):
            if base not in set(sub.Stage):
                continue
            for m in LADDER_METRICS:
                if sub[m].isna().all():
                    continue
                try:
                    t = paired_compare(sub, "Stage", m, base)
                except (KeyError, ValueError):
                    continue
                t.insert(0, "dataset", key)
                t.insert(1, "Reference", base)
                tests.append(t)
    if tests:
        allt = pd.concat(tests, ignore_index=True)
        allt.to_csv(os.path.join(out, "table_ladder_paired_tests.csv"), index=False)
    else:
        allt = pd.DataFrame()
    return tab, allt


def cross_dataset_meta(ladder, out, alpha=0.05):
    """Does each component replicate across datasets? Counted, then tested."""
    from scipy.stats import binomtest, wilcoxon

    rows = []
    # The ladder is cumulative, so a component's own contribution is its stage
    # against the stage immediately before it. Comparing everything to S2 would
    # report each stage's accumulated position on the ladder and label it the
    # component's effect. MASE columns are omitted: within a dataset MASE is
    # MAE divided by a constant, so its relative change is identical to MAE's
    # and printing both would suggest two agreeing results where there is one.
    prev = {"S2": "S1", "S3": "S2", "S4": "S3", "S5": "S4", "S6": "S5"}
    present = set(ladder.Stage)
    pairs = [(st, prev[st]) for st in ("S2", "S3", "S4", "S5", "S6")
             if st in present and prev.get(st) in present]
    for metric in ("MAE", "Shock MAE"):
        for stage, ref in pairs:
            per_ds = []
            for key, sub in ladder.groupby("dataset", sort=False):
                piv = sub.pivot_table(index="seed", columns="Stage", values=metric)
                if ref not in piv.columns or stage not in piv.columns:
                    continue
                pair = piv[[ref, stage]].dropna()
                if len(pair) < 2:
                    continue
                d = (pair[stage] - pair[ref]).values      # <0 : stage improves
                try:
                    p = wilcoxon(pair[stage].values, pair[ref].values).pvalue
                except ValueError:
                    p = float("nan")
                per_ds.append(dict(dataset=key, mean_diff=float(d.mean()),
                                   rel=float(d.mean() / pair[ref].mean() * 100),
                                   improves=bool(d.mean() < 0), p=p,
                                   k=int((d < 0).sum()), n=len(d)))
            if not per_ds:
                continue
            pd_df = pd.DataFrame(per_ds)
            k = int(pd_df["improves"].sum())
            m = len(pd_df)
            bt = binomtest(k, m, 0.5)
            rows.append(dict(
                Metric=metric, Stage=stage, Reference=ref, Datasets=m,
                **{"Improves in k/n datasets": f"{k}/{m}",
                   "Sign-test p": bt.pvalue,
                   "Datasets with within-dataset p<0.05":
                       int((pd_df["p"] < alpha).sum()),
                   "Mean relative change (%)": round(float(pd_df["rel"].mean()), 3),
                   "Per-dataset relative change (%)":
                       "; ".join(f"{r.dataset}:{r.rel:+.1f}"
                                 for r in pd_df.itertuples())}))
    meta = pd.DataFrame(rows)
    if len(meta):
        meta.to_csv(os.path.join(out, "paper_ext_table_replication.csv"), index=False)
    return meta


def arch_headroom_analysis(arch, out):
    """Headroom versus realized gain ACROSS ARCHITECTURES, within each network.

    A third source of variation, and the one least open to objection. The
    series-level analysis in run_crossseries.py varies the data and has to
    argue that the association is not a between-network artifact; the
    dataset-level view has an effective sample size of four. Here the data are
    held completely fixed and only the model that maps the window changes, so
    an association between how badly a model does on levels and how much
    reformulating the target helps it cannot come from any property of the
    traffic at all.

    NLinear is excluded, and must be: its original-series configuration already
    performs the reformulation, so its "gain" measures double differencing and
    its headroom is not the headroom of a level model.
    """
    from scipy.stats import pearsonr, spearmanr

    a = arch[~arch.Model.isin(REFORMULATING_ARCHS)]
    g = (a.groupby(["dataset", "Model", "Input Type"], sort=False)["MAE"]
          .mean().reset_index()
          .pivot_table(index=["dataset", "Model"], columns="Input Type",
                       values="MAE").reset_index())
    h = (a[a["Input Type"] == "Original-series"]
         .groupby(["dataset", "Model"], sort=False)["MASE-1"].mean()
         .rename("headroom").reset_index())
    d = g.merge(h, on=["dataset", "Model"])
    if not {"Original-series", "Delta-series"} <= set(d.columns):
        return pd.DataFrame(), pd.DataFrame()
    d["gain (%)"] = ((d["Original-series"] - d["Delta-series"])
                     / d["Original-series"] * 100)
    d = d.rename(columns={"Original-series": "MAE (original)",
                          "Delta-series": "MAE (Delta)"})
    d.to_csv(os.path.join(out, "arch_headroom_cells.csv"), index=False)

    rows = []
    for key, sub in d.groupby("dataset", sort=False):
        if len(sub) < 4 or sub["headroom"].std() == 0:
            continue
        rho, p_s = spearmanr(sub["headroom"], sub["gain (%)"])
        r, p_p = pearsonr(sub["headroom"], sub["gain (%)"])
        rows.append(dict(dataset=key, architectures=len(sub),
                         headroom_min=sub["headroom"].min(),
                         headroom_max=sub["headroom"].max(),
                         gain_min=sub["gain (%)"].min(),
                         gain_max=sub["gain (%)"].max(),
                         spearman=float(rho), spearman_p=float(p_s),
                         pearson=float(r), pearson_p=float(p_p)))
    per = pd.DataFrame(rows)

    # pooled over cells with the network mean removed from both variables
    dd = d.copy()
    dd["hw"] = dd["headroom"] - dd.groupby("dataset")["headroom"].transform("mean")
    dd["gw"] = dd["gain (%)"] - dd.groupby("dataset")["gain (%)"].transform("mean")
    rho, p_s = spearmanr(dd["hw"], dd["gw"])
    pooled = pd.DataFrame([dict(cells=len(dd), networks=dd.dataset.nunique(),
                                spearman_within=float(rho),
                                p=float(p_s))])
    if len(per):
        per.to_csv(os.path.join(out, "paper_ext_table_arch_headroom.csv"),
                   index=False)
    pooled.to_csv(os.path.join(out, "arch_headroom_pooled.csv"), index=False)
    print(f"\n  headroom vs gain ACROSS ARCHITECTURES, network-demeaned: "
          f"Spearman={rho:+.3f} (p={p_s:.2e}) over {len(dd)} "
          f"network x architecture cells")
    print("  This holds the data fixed and varies only the model, so it cannot "
          "be a property of the traffic.")
    return per, pooled


def headroom_analysis(ladder, out):
    """Why does the Delta-series gain differ so much between datasets?

    One candidate explanation is mechanical rather than architectural: the gain
    is large exactly where the original-series model is bad. MASE-1 of stage S1
    measures that directly -- it is the level model's error divided by the error
    of a no-change forecast, so S1 MASE-1 > 1 means the level model is worse
    than doing nothing and there is room for a representation that predicts
    change instead. This table pairs, per dataset and seed, the S1 headroom
    with the realized S1 -> S2 reduction, so the association can be reported
    rather than asserted.
    """
    piv = ladder.pivot_table(index=["dataset", "seed"], columns="Stage",
                             values=["MAE", "MASE-1", "Shock MAE"])
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv = piv.reset_index()
    if "MAE_S1" not in piv or "MAE_S2" not in piv:
        return pd.DataFrame()
    piv["Delta reduction (%)"] = (piv["MAE_S1"] - piv["MAE_S2"]) / piv["MAE_S1"] * 100
    piv["S1 headroom (MASE-1)"] = piv["MASE-1_S1"]
    keep = ["dataset", "seed", "MAE_S1", "MAE_S2", "Delta reduction (%)",
            "S1 headroom (MASE-1)", "MASE-1_S2"]
    piv[keep].to_csv(os.path.join(out, "raw_headroom_perseed.csv"), index=False)

    g = piv.groupby("dataset", sort=False)
    tab = pd.DataFrame({
        "S1 MASE-1 (headroom)": g["S1 headroom (MASE-1)"].mean().round(3),
        "S2 MASE-1": g["MASE-1_S2"].mean().round(3),
        "Delta MAE reduction (%)": g["Delta reduction (%)"].mean().round(2),
        "Delta reduction std": g["Delta reduction (%)"].std().round(2),
        "seeds": g.size(),
    }).reset_index()
    if len(tab) >= 3:
        from scipy.stats import pearsonr, spearmanr
        r, pr = pearsonr(tab["S1 MASE-1 (headroom)"], tab["Delta MAE reduction (%)"])
        rho, ps = spearmanr(tab["S1 MASE-1 (headroom)"], tab["Delta MAE reduction (%)"])
        tab.attrs["pearson"] = (r, pr)
        tab.attrs["spearman"] = (rho, ps)
        print(f"\n  headroom vs realized gain across {len(tab)} datasets: "
              f"Pearson r={r:.3f} (p={pr:.4f}), Spearman rho={rho:.3f} (p={ps:.4f})")
        print("  NOTE: n = number of datasets, so this correlation is descriptive; "
              "the per-series version in run_crossseries.py is the powered test.")
    tab.to_csv(os.path.join(out, "paper_ext_table_headroom.csv"), index=False)
    return tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="default",
                    help="'default' (KOSPO + three hourly public sets), 'all', "
                         "'daily', or comma-separated keys")
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--blocks", default="arch,ladder", help="arch,ladder")
    ap.add_argument("--windows", default="",
                    help="override the per-dataset window grid, e.g. 1,7,14,21")
    ap.add_argument("--out", default="results/crossdataset")
    ap.add_argument("--reaggregate", action="store_true",
                    help="skip training: rebuild every summary table from the "
                         "raw per-seed CSVs already in --out. Use after an "
                         "aggregation rule changes; no model is retrained and "
                         "the raw files are not modified.")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    blocks = tuple(b.strip() for b in args.blocks.split(",") if b.strip())
    windows = [int(w) for w in args.windows.split(",")] if args.windows else None
    datasets = expand(args.datasets)
    os.makedirs(args.out, exist_ok=True)
    if args.reaggregate:
        device = None
    else:
        from src.train_utils import get_device
        device = get_device()
    print(f"Device: {device} | datasets={datasets} | seeds={seeds} "
          f"| blocks={blocks}")
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(dict(datasets=datasets, seeds=seeds, tau=args.tau,
                       blocks=list(blocks), windows=windows), f, indent=2)

    if args.reaggregate:
        ap_arch = os.path.join(args.out, "raw_arch_perseed.csv")
        ap_lad = os.path.join(args.out, "raw_ladder_perseed.csv")
        arch = pd.read_csv(ap_arch) if os.path.exists(ap_arch) else None
        ladder = pd.read_csv(ap_lad) if os.path.exists(ap_lad) else None
        if arch is None and ladder is None:
            raise SystemExit(f"--reaggregate found no raw per-seed CSV in "
                             f"{args.out}")
        print(f"re-aggregating from raw per-seed files in {args.out} "
              f"(no training)")
    else:
        arch, ladder = run(datasets, seeds, args.tau, device, args.out, blocks,
                           windows)

    pd.set_option("display.width", 220)
    if arch is not None:
        tab, ds_tab, _ = summarize_arch(arch, args.out)
        print("\n" + "=" * 78)
        print("  DELTA-SERIES EFFECT BY DATASET")
        print(f"  pooled over windows and over the architectures that do not "
              f"themselves\n  reformulate (excluded: "
              f"{', '.join(REFORMULATING_ARCHS)})")
        print("=" * 78)
        print(ds_tab.to_string(index=False))
        per_arch, pooled_arch = arch_headroom_analysis(arch, args.out)
        if len(per_arch):
            print("\n--- headroom vs gain across architectures, per network ---")
            print(per_arch.to_string(index=False,
                                     float_format=lambda v: f"{v:.4g}"))
    if ladder is not None:
        ltab, tests = summarize_ladder(ladder, args.out)
        print("\n" + "=" * 78)
        print("  COMPONENT LADDER BY DATASET")
        print("=" * 78)
        print(ltab.to_string(index=False))

        if "stop_epoch" in ladder.columns:
            # Does the epoch cap ever bind? A cap that binds on some stages and
            # not others would be the same protocol asymmetry early stopping
            # was added to remove, so it is measured rather than assumed away.
            from src.pipeline import LADDER_EPOCHS
            se = (ladder.dropna(subset=["stop_epoch"])
                        .groupby("Stage")["stop_epoch"]
                        .agg(runs="count", median="median", max="max"))
            se["hit cap k/n"] = [
                f"{int((g['stop_epoch'] >= LADDER_EPOCHS).sum())}/{len(g)}"
                for _, g in ladder.dropna(subset=["stop_epoch"]).groupby("Stage")]
            print("\n" + "=" * 78)
            print(f"  EPOCHS CONSUMED  (cap = {LADDER_EPOCHS}, patience = 10)")
            print("=" * 78)
            print(se.to_string())
            print("  A stage that hits the cap was still improving when it was "
                  "cut off; the comparison against a stage that stopped on its "
                  "own is then partly a comparison of training budgets.")

        meta = cross_dataset_meta(ladder, args.out)
        if len(meta):
            print("\n" + "=" * 78)
            print("  REPLICATION ACROSS DATASETS")
            print("=" * 78)
            print(meta.drop(columns=["Per-dataset relative change (%)"])
                      .to_string(index=False))
            for _, r in meta.iterrows():
                print(f"    {r.Stage} / {r.Metric:14s}: "
                      f"{r['Per-dataset relative change (%)']}")
        hr = headroom_analysis(ladder, args.out)
        if len(hr):
            print("\n--- Delta-series gain vs original-series headroom ---")
            print(hr.to_string(index=False))

    print(f"\nDone. Artifacts in {args.out}")


if __name__ == "__main__":
    main()
