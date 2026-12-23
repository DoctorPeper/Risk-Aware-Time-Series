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
import contextlib
import os
import shutil
import sys
import tempfile

import matplotlib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import figures_ext as F


@contextlib.contextmanager
def enlarged_text(scale):
    """Draw with every text element scaled by ``scale``.

    Reviewer 2 asked for larger labels and legends. The cause is not the font
    sizes on their own but the combination: ``figures_ext`` draws at six to
    seven inches wide and the manuscript places the result in a 3.5-inch
    column, so a 9 pt tick label is rendered at roughly 5 pt on the page.

    Scaling cannot be done through rcParams alone, because the drawing code
    passes explicit ``fontsize=`` arguments to legends, titles, annotations and
    tick labels, and an explicit argument wins over the default. This context
    manager therefore raises the rcParams defaults *and* multiplies any
    explicit ``fontsize`` that reaches the patched methods, so both paths scale
    together and the relative hierarchy the figures were designed with is
    preserved. Everything is restored on exit, so importing this module cannot
    change how other scripts draw.
    """
    if scale == 1.0:
        yield
        return

    keys = ("font.size", "axes.labelsize", "axes.titlesize", "xtick.labelsize",
            "ytick.labelsize", "legend.fontsize", "figure.titlesize")
    saved_rc = {k: matplotlib.rcParams[k] for k in keys}
    for k in keys:
        v = matplotlib.rcParams[k]
        if isinstance(v, (int, float)):
            matplotlib.rcParams[k] = v * scale
        else:  # named sizes such as "medium" resolve against font.size
            matplotlib.rcParams[k] = matplotlib.font_manager.font_scalings.get(
                v, 1.0) * saved_rc["font.size"] * scale

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    # Some axis labels carry a trailing reading note after an em dash, such as
    # "... (%)  -- negative is better". At the original text size it fitted
    # inside the panel; enlarged, it runs past the axis and is clipped. The
    # note duplicates what the manuscript caption already states, so it is
    # dropped rather than shrunk back.
    def _trim(label):
        if isinstance(label, str) and "\u2014" in label and len(label) > 40:
            return label.split("\u2014")[0].rstrip()
        return label

    saved_axis = []
    for name in ("set_xlabel", "set_ylabel"):
        fn = getattr(Axes, name)
        saved_axis.append((name, fn))

        def wrap_axis(fn=fn):
            def inner(self, label=None, *a, **kw):
                return fn(self, _trim(label), *a, **kw)
            return inner

        setattr(Axes, name, wrap_axis())

    targets = [(Axes, n) for n in
               ("legend", "set_title", "annotate", "text",
                "set_xticklabels", "set_yticklabels")]
    targets += [(Figure, n) for n in ("suptitle", "legend")]
    saved_fn = []
    for cls, name in targets:
        fn = getattr(cls, name, None)
        if fn is None:
            continue
        saved_fn.append((cls, name, fn))

        def wrap(fn=fn):
            def inner(*a, **kw):
                fs = kw.get("fontsize")
                if isinstance(fs, (int, float)):
                    kw["fontsize"] = fs * scale
                return fn(*a, **kw)
            return inner

        setattr(cls, name, wrap())
    try:
        yield
    finally:
        for cls, name, fn in saved_fn:
            setattr(cls, name, fn)
        for name, fn in saved_axis:
            setattr(Axes, name, fn)
        matplotlib.rcParams.update(saved_rc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/ext_full")
    ap.add_argument("--out", default="IEEE-TNSM-LaTex/figures")
    ap.add_argument("--font-scale", type=float, default=1.45,
                    help="multiply every text size by this. The default was\n                         chosen by rendering the result at the width the\n                         manuscript places it and reading the labels.")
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

    with enlarged_text(args.font_scale):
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
          f"regenerated at font scale {args.font_scale:g} -> {args.out}")
    if missing:
        print("missing upstream artifacts:")
        for m in missing:
            print("  -", m)
    print("\nFig. 1 is hand-drawn and is not regenerated here.")


if __name__ == "__main__":
    main()
