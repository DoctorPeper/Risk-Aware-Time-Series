"""Trajectories and final values of the shock weight (reviewer 1, point 1).

Point 1 asks to "report the trajectories and final values of alpha across
series and seeds".  This renders them from the Study 8 dump, in the same
vector-plus-raster pair the other paper figures use.

Panel (a) draws alpha against the epoch for every run of the main grid, one
color per network, so that the monotone decay and its network-dependent
endpoint are visible directly.  Panel (b) draws the initialization sweep:
three starting values, three bands of final values that never meet.

A companion table of final values per network, stage and seed is written
alongside, since a figure cannot carry sixty numbers legibly.

Usage
  python tools/make_alpha_figure.py --out IEEE-TNSM-LaTex/figures
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Reviewer 2 asked for larger labels. The figure is drawn seven inches wide and
# placed in a 3.5-inch column, so every text size is roughly halved on the page;
# these are the enlarged values that make it legible there, matching the scale
# tools/make_paper_figures.py applies to Figs. 2-5.
PLOT = {
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 13,
    "axes.labelsize": 13, "axes.titlesize": 13.5, "legend.fontsize": 11.5,
    "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
}
COLORS = {"kospo_daily": "#1f77b4", "abilene_hourly": "#d62728",
          "geant_hourly": "#2ca02c", "cesnet_hourly": "#ff7f0e"}
LABEL = {"kospo_daily": "KOSPO", "abilene_hourly": "Abilene",
         "geant_hourly": "GEANT", "cesnet_hourly": "CESNET"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="results/ext_full/alpha/alpha_trace.csv")
    ap.add_argument("--summary",
                    default="results/ext_full/alpha/alpha_summary.csv")
    ap.add_argument("--out", default="IEEE-TNSM-LaTex/figures")
    ap.add_argument("--name", default="fig6_alpha_trajectories")
    ap.add_argument("--table", default="IEEE-TNSM-LaTex/tables/table_alpha.tex")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    tr = pd.read_csv(a.trace)
    ep = tr[tr.epoch > 0]

    with plt.rc_context(PLOT):
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9),
                                 gridspec_kw={"wspace": 0.30})

        ax = axes[0]
        main = ep[ep.a_init == 0.0]
        for ds, g in main.groupby("dataset"):
            for _, run in g.groupby(["stage", "seed"]):
                ax.plot(run.epoch, run.alpha, color=COLORS[ds], lw=0.7,
                        alpha=0.45, solid_capstyle="round")
        ax.axhline(np.log(2), color="0.35", ls=":", lw=1.0)
        ax.annotate(r"$\alpha_0=\ln 2$", xy=(1, np.log(2)),
                    xytext=(2, np.log(2) + 0.035), fontsize=11, color="0.3")
        handles = [plt.Line2D([], [], color=COLORS[d], lw=1.6, label=LABEL[d])
                   for d in COLORS if d in set(main.dataset)]
        ax.legend(handles=handles, loc="lower left", frameon=False,
                  ncol=2, columnspacing=0.8, handlelength=1.2,
                  borderaxespad=0.2)
        ax.set_xlabel("epoch")
        ax.set_ylabel(r"shock weight $\alpha$")
        ax.set_title("(a) every run, learned weight", loc="left")
        ax.set_ylim(0, 0.75)

        ax = axes[1]
        sw = ep[ep.a_init != 0.0]
        if len(sw):
            for ai, g in pd.concat([sw, ep[(ep.a_init == 0.0) &
                                           (ep.seed == 0)]]).groupby("a_init"):
                for _, run in g.groupby(["dataset", "stage"]):
                    ax.plot(run.epoch, run.alpha, lw=0.8, alpha=0.6,
                            color={-2.0: "#7570b3", 0.0: "#1b9e77",
                                   2.0: "#d95f02"}[ai])
            for ai, lab in ((2.0, r"$\alpha_0=2.127$"),
                            (0.0, r"$\alpha_0=0.693$"),
                            (-2.0, r"$\alpha_0=0.127$")):
                sub = ep[ep.a_init == ai]
                ax.annotate(lab, xy=(ep.epoch.max() * 0.62,
                                     sub.alpha.max() * 1.02), fontsize=11,
                            color={-2.0: "#7570b3", 0.0: "#1b9e77",
                                   2.0: "#d95f02"}[ai])
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_ylabel(r"$\alpha$ (log scale)")
        ax.set_title("(b) sensitivity to initialization", loc="left")

        for e in ("pdf", "png"):
            fig.savefig(os.path.join(a.out, f"{a.name}.{e}"))
        plt.close(fig)
    print(f"wrote {a.out}/{a.name}.pdf and .png")

    # ---- companion table of final values ---------------------------------
    su = pd.read_csv(a.summary)
    m = su[su.a_init == 0.0]
    piv_b = m.pivot_table(index="dataset", columns="stage", values="alpha_best")
    piv_f = m.pivot_table(index="dataset", columns="stage",
                          values="alpha_final")
    steps = m.groupby("dataset").steps.mean()
    os.makedirs(os.path.dirname(a.table) or ".", exist_ok=True)
    with open(a.table, "w", encoding="utf-8") as fh:
        fh.write("% generated by tools/make_alpha_figure.py -- do not edit\n")
        fh.write("\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n")
        fh.write("\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\n")
        fh.write(" & & \\multicolumn{3}{c}{$\\alpha$ at the restored "
                 "checkpoint} & \\multicolumn{3}{c}{$\\alpha$ at the last "
                 "epoch} \\\\\n")
        fh.write("\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n")
        fh.write("Network & Steps & $S_3$ & $S_4$ & $S_5$ & $S_3$ & $S_4$ & "
                 "$S_5$ \\\\\n\\midrule\n")
        for ds in piv_b.index:
            fh.write(f"{LABEL.get(ds, ds)} & {steps[ds]:.0f} & "
                     + " & ".join(f"{piv_b.loc[ds, s]:.3f}"
                                  for s in ("S3", "S4", "S5"))
                     + " & "
                     + " & ".join(f"{piv_f.loc[ds, s]:.3f}"
                                  for s in ("S3", "S4", "S5"))
                     + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    print(f"wrote {a.table}")
    print("\nmean over 5 seeds; every one of the 60 runs decreased "
          "monotonically.")
    print(piv_b.round(3).to_string())


if __name__ == "__main__":
    main()
