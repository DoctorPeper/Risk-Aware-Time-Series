"""
Regenerate the manuscript's figures from the result files.

``run_extension_pipeline.py`` draws the analysis figures into
``results/<root>/figures`` under their study names (figE1, figE2, ...). Those
are the browsing copies: each carries a headline inside the image, which is
what you want when the PNG is opened on its own.

A journal figure is different. Its headline belongs in the LaTeX caption, not
inside the image, and the file has to be the vector PDF -- LaTeX embeds the PDF
whenever one exists beside the PNG, so editing the PNG by hand changes nothing
in the compiled paper. This script therefore redraws the same figures with the
in-image titles suppressed, writes BOTH formats, and names them after the
figure numbers used in the manuscript:

    Fig. 2  fig2_headroom_vs_gain
    Fig. 3  fig3a_component_effect_global_mae
            fig3b_component_effect_shock_mae
    Fig. 4  fig4a_reliability
            fig4b_sigma_ranking
    Fig. 5  fig5_threshold_sensitivity

Fig. 1 is drawn by hand and is not produced here.

Usage:
    python tools/make_paper_figures.py --results results/ext_full \
        --out IEEE-TNSM-LaTex/figures
"""
import argparse
import os
import shutil
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import figures_ext as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/ext_full")
    ap.add_argument("--out", default="IEEE-TNSM-LaTex/figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    def read(*parts):
        p = os.path.join(args.results, *parts)
        return pd.read_csv(p) if os.path.exists(p) else None

    tmp = tempfile.mkdtemp(prefix="paperfigs_")
    made, missing = [], []

    def take(built, name):
        """Move both formats of a freshly drawn figure under its paper name."""
        if not built:
            return
        stem = os.path.splitext(built)[0]
        for ext in (".pdf", ".png"):
            src = stem + ext
            if os.path.exists(src):
                dst = os.path.join(args.out, name + ext)
                shutil.copyfile(src, dst)
                made.append(dst)

    eff = read("crossseries", "per_series_effects.csv")
    if eff is not None and len(eff):
        take(F.fig_e1_headroom(tmp, eff, title=False), "fig2_headroom_vs_gain")
    else:
        missing.append("Fig. 2 (crossseries/per_series_effects.csv)")

    meta = read("crossdataset", "paper_ext_table_replication.csv")
    if meta is not None and len(meta):
        take(F.fig_e2_component_replication(tmp, meta, "MAE", title=False),
             "fig3a_component_effect_global_mae")
        take(F.fig_e2_component_replication(tmp, meta, "Shock MAE", title=False),
             "fig3b_component_effect_shock_mae")
    else:
        missing.append("Fig. 3 (crossdataset/paper_ext_table_replication.csv)")

    curve = read("calibration", "calibration_curve.csv")
    if curve is not None and len(curve):
        cal = read("calibration", "paper_ext_table_calibration.csv")
        # two files, so the manuscript labels the panels with \subfloat rather
        # than carrying the labels inside the images
        take(F.fig_e7_calibration(tmp, curve, cal, subcaptions=False,
                                  panel="a"), "fig4a_reliability")
        take(F.fig_e7_calibration(tmp, curve, cal, subcaptions=False,
                                  panel="b"), "fig4b_sigma_ranking")
    else:
        missing.append("Fig. 4 (calibration/calibration_curve.csv)")

    tau = read("tau", "tau_component_effects.csv")
    if tau is not None and len(tau):
        take(F.fig_e4_tau(tmp, tau, "Shock MAE", title=False),
             "fig5_threshold_sensitivity")
    else:
        missing.append("Fig. 5 (tau/tau_component_effects.csv)")

    shutil.rmtree(tmp, ignore_errors=True)
    for m in sorted(made):
        print("  wrote", m)
    print(f"\n{len(made) // 2} image files for Figs. 2-5 "
          f"regenerated -> {args.out}")
    if missing:
        print("missing upstream artifacts:")
        for m in missing:
            print("  -", m)
    print("\nFig. 1 is hand-drawn and is not regenerated here.")


if __name__ == "__main__":
    main()
