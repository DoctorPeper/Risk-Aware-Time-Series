"""Experiment manifest, generated from the result files (reviewer 1, point 9).

The reviewer read three counts in the manuscript as contradictory -- 24
architecture-window combinations, denominators of 50, and 20 network-
architecture combinations.  They are all correct; they count different things,
and no table says which.  Writing the manifest by hand is how that happened, so
this builds it from the dumps instead:

  24 = 6 architectures x 4 windows, PER DATASET
  50 = 5 architectures x 10 seeds, pooled, NLinear EXCLUDED
  20 = 5 architectures x 4 networks, NLinear EXCLUDED

NLinear is excluded from pooled Delta-vs-original figures by
``REFORMULATING_ARCHS`` in run_crossdataset.py and run_horizon.py, because a
direct linear map on the raw level already performs the reformulation the
Delta-series representation is meant to supply; it is reported on its own in
the reformulating-control table.  The window sets also differ by dataset -- the
hourly networks use {1, 12, 24, 48} and kospo_daily uses {1, 7, 14, 21} -- so
"four windows" is true of each dataset but they are not the same four.

Usage
  python tools/make_manifest.py                      # console
  python tools/make_manifest.py --latex paper/tables/table_manifest.tex
"""
import argparse
import glob
import os

import pandas as pd

# Factors in the order they should be reported; label -> column name.
FACTORS = [("networks", "dataset"), ("series", None), ("stages", "Stage"),
           ("architectures", "Model"), ("inputs", "Input Type"),
           ("windows", "Window"), ("horizons", "horizon"), ("thresholds", "tau"),
           ("seeds", "seed")]

STUDY = {
    "crossdataset": "2  cross-network ladder and architectures",
    "crossseries": "2b cross-series replication",
    "global_all_series": "2c all-series robustness",
    "tau": "3  shock-threshold sensitivity",
    "calibration": "4  uncertainty calibration",
    "operational": "5  decision-cost and behaviour",
    "horizon": "6  multi-horizon",
    "alpha": "8  shock-weight trajectories",
    "alpha_ablation": "9  shock-weight ablation",
}


def levels(d, col):
    if col is None or col not in d.columns:
        return None
    return sorted(d[col].dropna().unique().tolist())


def describe(path):
    d = pd.read_csv(path)
    study = STUDY.get(path.split(os.sep)[-2], path.split(os.sep)[-2])
    rec = dict(study=study, file=os.path.basename(path), rows=len(d))
    n_series = None
    if {"Region", "Traffic"} <= set(d.columns):
        n_series = d.groupby(["dataset", "Region", "Traffic"]).ngroups
    parts = []
    for label, col in FACTORS:
        if label == "series":
            if n_series:
                parts.append(f"{n_series} series")
            continue
        v = levels(d, col)
        if v is None:
            continue
        if label in ("windows", "horizons", "thresholds") and len(v) <= 8:
            parts.append(f"{len(v)} {label} ({', '.join(str(x) for x in v)})")
        elif label == "architectures":
            parts.append(f"{len(v)} {label} ({', '.join(v)})")
        else:
            parts.append(f"{len(v)} {label}")
    rec["factors"] = "; ".join(parts)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/ext_full")
    ap.add_argument("--latex")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.root, "*", "raw_*.csv")))
    if not files:
        raise SystemExit(f"no raw_*.csv under {a.root}")
    man = pd.DataFrame([describe(p) for p in files]).sort_values(["study", "file"])

    print("=" * 110)
    print("EXPERIMENT MANIFEST  (generated from the result files)")
    print("=" * 110)
    for study, g in man.groupby("study"):
        print(f"\n{study}")
        for _, r in g.iterrows():
            print(f"   {r.file:38s} {r.rows:6d} rows   {r.factors}")
    print(f"\ntotal scored rows across all studies: {man.rows.sum()}")

    # The three counts the reviewer flagged, recomputed rather than asserted.
    arch = os.path.join(a.root, "crossdataset", "raw_arch_perseed.csv")
    if os.path.exists(arch):
        d = pd.read_csv(arch)
        n_arch, n_net = d.Model.nunique(), d.dataset.nunique()
        n_seed = d.seed.nunique()
        per_ds_windows = d.groupby("dataset").Window.nunique()
        pooled = n_arch - 1          # NLinear excluded
        print("\n" + "=" * 110)
        print("THE THREE COUNTS, RECOMPUTED")
        print("=" * 110)
        print(f"  {n_arch} architectures x {per_ds_windows.min()} windows per dataset"
              f"            = {n_arch * per_ds_windows.min()}   (per-dataset "
              f"architecture-window grid)")
        print(f"  {pooled} architectures (NLinear excluded) x {n_seed} seeds"
              f"       = {pooled * n_seed}   (pooled Delta-vs-original denominator)")
        print(f"  {pooled} architectures (NLinear excluded) x {n_net} networks"
              f"    = {pooled * n_net}   (architecture-level headroom cells)")
        print(f"\n  window sets by dataset:")
        for ds, g in d.groupby("dataset"):
            print(f"    {ds:16s} {[int(w) for w in sorted(g.Window.unique())]}")
        print(f"\n  full architecture grid: {n_net} networks x "
              f"{per_ds_windows.min()} windows x {n_arch} architectures x "
              f"{d['Input Type'].nunique()} input types x {n_seed} seeds = "
              f"{len(d)} fits (= rows in the file)")

    if a.latex:
        os.makedirs(os.path.dirname(a.latex) or ".", exist_ok=True)

        def esc(x):
            return (str(x).replace("_", r"\_").replace("%", r"\%")
                    .replace("&", r"\&"))

        def breakable(x):
            """A ttfamily file name has no break points of its own, so a narrow
            column overflows.  Allow breaks after the separators."""
            return (esc(x).replace(r"\_", r"\_\allowbreak{}")
                    .replace(".", r".\allowbreak{}"))

        col = r">{\raggedright\arraybackslash}p"
        with open(a.latex, "w", encoding="utf-8") as fh:
            fh.write("% generated by tools/make_manifest.py -- do not edit\n")
            fh.write("\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n")
            fh.write(f"\\begin{{tabular}}{{@{{}}{col}{{0.145\\textwidth}}"
                     f"{col}{{0.165\\textwidth}}r {col}{{0.40\\textwidth}}"
                     f"@{{}}}}\n\\toprule\n")
            fh.write("Study & Artifact & Rows & Design \\\\\n\\midrule\n")
            prev = None
            for _, r in man.iterrows():
                st = "" if r.study == prev else esc(r.study)
                prev = r.study
                fh.write(f"{st} & {{\\ttfamily {breakable(r.file)}}} & "
                         f"{r.rows} & {esc(r.factors)} \\\\\n")
            fh.write("\\bottomrule\n\\end{tabular}\n")
        print(f"\nwrote {a.latex}")


if __name__ == "__main__":
    main()
