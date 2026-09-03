"""
Figures for the extended study.

Each figure answers one question that a table answers less well, and none of
them is decorative:

E1  Where does the Delta-series gain come from?  Realized gain against the
    original-series model's headroom, one point per series, coloured by
    dataset. This is the figure the heterogeneity claim stands or falls on, so
    it plots every series rather than the four dataset means.

E2  Does each component replicate?  A per-dataset forest-style view of the
    marginal effect of each ladder stage, with zero marked, so a reader sees
    directly which components change sign between datasets.

E3  What does resolution do?  Shock-labelled test targets and shock rate at
    daily versus hourly sampling, which is the evidence that the daily public
    benchmarks cannot support a shock-only analysis at all.

E4  Threshold sensitivity.  Each component's shock-region effect as a function
    of tau, with the sign boundary marked.

E7  Does the predicted uncertainty mean anything?  Left, the reliability
    curve: empirical coverage of the central predictive interval against its
    nominal level, globally and on the shock-only subset. The gap between the
    two is the figure's point -- the predictive distribution is close to
    calibrated overall and badly over-confident exactly where the paper cares.
    Right, the two discrimination statistics that survive that miscalibration,
    since both are rank-based.

E8  Is the headroom relationship an artifact of a shared baseline?  Headroom
    estimated on the held-out monitoring slice, before the test period is
    touched, against the realized test-period gain. Left is the association
    that shares nothing between its axes; right is how well the development-
    period estimate tracks the test-period one the manuscript reports.

E6  Does the horizon change the story?  Two panels: the distribution of the
    per-series Delta-series gain at each forecast horizon, and the headroom of
    the level model at each horizon. Plotting both together is the point --
    the gain moves with the horizon because the headroom does.

Every figure is written as a 300 dpi PNG and a vector PDF; the PDFs are the
versions to submit. Colours come from a colour-blind-safe qualitative set and
every series is also distinguished by marker shape, so the figures survive
greyscale printing.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Okabe-Ito: qualitative, colour-blind safe, prints legibly in greyscale
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9",
           "#F0E442", "#000000"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.autolayout": True,
})


def _save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    png = os.path.join(out, f"{name}.png")
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(os.path.join(out, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)
    return png


def _subcaption(ax, text, y=-0.26):
    """Panel label under the axes rather than over it.

    A title sits between the panel and whatever is above it -- the figure's own
    caption, or the running text -- and on a two-panel figure it reads as a
    heading for the wrong thing. Putting the (a)/(b) label below the x axis puts
    it next to the caption that explains it, which is where a reader looks. The
    coordinates are axes-relative, so the label tracks the axes when the layout
    engine moves them, and ``bbox_inches="tight"`` in :func:`_save` grows the
    saved figure to include it.
    """
    ax.text(0.5, y, text, transform=ax.transAxes, ha="center", va="top",
            fontsize=9)


def fig_e1_headroom(out, eff, x="S1 headroom (MASE-1)", y="Delta gain (%)",
                    title=True):
    """Realized Delta-series gain against original-series headroom, per series."""
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    for i, (key, sub) in enumerate(eff.groupby("dataset", sort=False)):
        ax.scatter(sub[x], sub[y], s=38, alpha=0.85,
                   color=PALETTE[i % len(PALETTE)],
                   marker=MARKERS[i % len(MARKERS)], edgecolor="white",
                   linewidth=0.6, label=key)
    d = eff[[x, y]].dropna()
    if len(d) >= 4:
        b = np.polyfit(d[x], d[y], 1)
        xs = np.linspace(d[x].min(), d[x].max(), 100)
        ax.plot(xs, np.polyval(b, xs), color="0.35", lw=1.2, ls="--",
                label="OLS fit")
    ax.axhline(0, color="0.2", lw=0.9)
    # MASE-1 = 1 is the point where the level model exactly matches a
    # no-change forecast: to its right the level model is worse than doing
    # nothing, which is where a change-based representation has room to help.
    ax.axvline(1.0, color="0.55", lw=0.9, ls=":")
    # The MASE-1 = 1 marker needs a label, and the label has to sit next to the
    # line without landing on the legend. The points are concentrated in the
    # lower-left and along the bottom, so the legend goes to the lower right,
    # which is empty, and the annotation keeps the top of the plot to itself.
    # The opaque bbox is belt-and-braces: if a future result set pushes a point
    # up there, the text stays readable instead of blending into a marker.
    # Open a clear strip above the data so the label sits on empty canvas
    # rather than on a marker. Annotating at a fixed axes fraction without
    # doing this is what put the text on top of a point the last time.
    ylo, yhi = float(d[y].min()), float(d[y].max())
    pad = 0.08 * (yhi - ylo)
    ax.set_ylim(ylo - pad, yhi + pad)
    # The region label rides with `title`: both are in-image explanatory text.
    # It is worth having when the PNG is opened on its own, and wrong in a paper
    # -- the caption says what the line means, and a bare arrow floating at the
    # top of an empty strip reads as pointing at nothing. Dropping it also lets
    # the y range close up, so the points fill the panel.
    if title:
        ax.set_ylim(ylo - pad, yhi + 0.26 * (yhi - ylo))
        ax.annotate("level model worse than no-change  →", xy=(1.06, 0.975),
                    xycoords=("data", "axes fraction"), fontsize=7.5,
                    color="0.30", va="top", ha="left")
    ax.set_xlabel("Original-series headroom  (MASE-1 of stage S1)")
    ax.set_ylabel("Realized Δ-series MAE reduction (%)")
    if title:
        ax.set_title("Δ-series gain is largest where the level model has "
                     "room to fail")
    ax.legend(loc="lower right", fontsize=8, ncol=1, framealpha=0.9,
              frameon=True, borderpad=0.5).get_frame().set_edgecolor("0.85")
    return _save(fig, out, "figE1_headroom_vs_gain")


def fig_e2_component_replication(out, meta, metric="Shock MAE", title=True):
    """Marginal effect of each ladder stage, per dataset, with zero marked."""
    sub = meta[meta.Metric == metric].copy()
    if not len(sub):
        return None
    recs = []
    for _, r in sub.iterrows():
        for part in str(r["Per-dataset relative change (%)"]).split(";"):
            if ":" not in part:
                continue
            ds, val = part.rsplit(":", 1)
            recs.append(dict(Stage=f"{r.Stage} vs {r.Reference}",
                             dataset=ds.strip(), value=float(val)))
    d = pd.DataFrame(recs)
    if not len(d):
        return None
    stages = list(dict.fromkeys(d.Stage))
    datasets = list(dict.fromkeys(d.dataset))
    fig, ax = plt.subplots(figsize=(6.6, 0.62 * len(stages) + 1.9))
    for i, ds in enumerate(datasets):
        s = d[d.dataset == ds]
        ypos = [stages.index(v) + (i - (len(datasets) - 1) / 2) * 0.16
                for v in s.Stage]
        ax.scatter(s.value, ypos, s=46, color=PALETTE[i % len(PALETTE)],
                   marker=MARKERS[i % len(MARKERS)], edgecolor="white",
                   linewidth=0.6, label=ds, zorder=3)
    ax.axvline(0, color="0.2", lw=1.0, zorder=2)
    ax.set_yticks(range(len(stages)))
    ax.set_yticklabels(stages)
    ax.invert_yaxis()
    ax.set_xlabel(f"Relative change in {metric} vs the preceding stage (%)  "
                  "— negative is better")
    if title:
        ax.set_title(f"Marginal effect of each component on {metric}, "
                     f"by dataset")
    ax.legend(loc="best", fontsize=8, ncol=2)
    return _save(fig, out, f"figE2_component_replication_"
                           f"{metric.replace(' ', '_').lower()}")


def fig_e3_resolution(out, summary):
    """Evaluable shock targets and shock rate, daily versus hourly."""
    d = summary.copy()
    d["source"] = d["dataset"].str.replace(r"_(daily|hourly)$", "", regex=True)
    piv = d.pivot_table(index="source", columns="resolution",
                        values=["Test shocks tau=2 (total)",
                                "Shock rate tau=2 (%)"])
    if piv.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
    for ax, field, ylab, logy in (
            (axes[0], "Test shocks tau=2 (total)",
             "Shock-labelled test targets (total)", True),
            (axes[1], "Shock rate tau=2 (%)", "Shock rate (%)", False)):
        cols = [c for c in ("daily", "hourly") if (field, c) in piv.columns]
        x = np.arange(len(piv.index))
        for i, c in enumerate(cols):
            ax.bar(x + (i - (len(cols) - 1) / 2) * 0.36,
                   piv[(field, c)].values, width=0.34,
                   color=PALETTE[i], label=c, edgecolor="white", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(piv.index, rotation=15)
        ax.set_ylabel(ylab)
        if logy:
            ax.set_yscale("symlog", linthresh=1)
        ax.legend(fontsize=8)
    axes[0].set_title("Sampling resolution decides whether a shock-only\n"
                      "analysis is possible at all", fontsize=9.5, loc="left")
    return _save(fig, out, "figE3_resolution_shock_availability")


def fig_e4_tau(out, eff, metric="Shock MAE", title=True):
    """Component effect as a function of the shock threshold."""
    d = eff[eff.Metric == metric]
    if not len(d):
        return None
    stages = sorted(d.Stage.unique())
    datasets = list(dict.fromkeys(d.dataset))
    fig, axes = plt.subplots(1, len(stages), figsize=(2.3 * len(stages) + 0.6, 3.2),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, st in zip(axes, stages):
        for i, ds in enumerate(datasets):
            s = d[(d.Stage == st) & (d.dataset == ds)].sort_values("tau")
            if not len(s):
                continue
            ax.plot(s.tau, s["Relative change (%)"], marker=MARKERS[i % len(MARKERS)],
                    color=PALETTE[i % len(PALETTE)], lw=1.3, ms=5, label=ds)
        ax.axhline(0, color="0.2", lw=1.0)
        ax.set_title(st, fontsize=9)
        ax.set_xlabel(r"shock threshold $\tau$")
    axes[0].set_ylabel(f"Relative change in {metric} (%)")
    axes[-1].legend(fontsize=7.5, loc="best")
    if title:
        fig.suptitle("Is the sign of each component's shock-region effect "
                     "stable in the threshold?", fontsize=10, y=1.04)
    return _save(fig, out, f"figE4_tau_sensitivity_"
                           f"{metric.replace(' ', '_').lower()}")


def fig_e5_gain_distribution(out, eff):
    """Distribution of per-series gains: replication, not just a mean."""
    cols = [c for c in ("Delta gain (%)", "Shock loss shock gain (%)",
                        "Head shock gain (%)") if c in eff.columns]
    if not cols:
        return None
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    data = [eff[c].dropna().values for c in cols]
    bp = ax.boxplot(data, vert=True, patch_artist=True, widths=0.55,
                    medianprops=dict(color="black", lw=1.4),
                    flierprops=dict(marker=".", markersize=4, alpha=0.6))
    for patch, colour in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(colour)
        patch.set_alpha(0.45)
        patch.set_edgecolor("0.3")
    for i, v in enumerate(data, 1):
        ax.scatter(np.full(len(v), i) + np.random.default_rng(0).normal(0, 0.05, len(v)),
                   v, s=12, color="0.25", alpha=0.5, zorder=3)
        ax.annotate(f"{int((v > 0).sum())}/{len(v)} improve",
                    xy=(i, ax.get_ylim()[1]), xytext=(0, -4),
                    textcoords="offset points", ha="center", va="top",
                    fontsize=7.5, color="0.3")
    ax.axhline(0, color="0.2", lw=1.0)
    ax.set_xticks(range(1, len(cols) + 1))
    ax.set_xticklabels([c.replace(" (%)", "").replace(" gain", "")
                        for c in cols], fontsize=8)
    ax.set_ylabel("Per-series relative improvement (%)")
    ax.set_title("Component effects across all evaluable series")
    return _save(fig, out, "figE5_gain_distribution")


def fig_e6_horizon(out, eff, x="S1 headroom (MASE-1)", y="Delta gain (%)"):
    """Per-series Delta-series gain and level-model headroom, against horizon.

    Left: the distribution of the realized gain at each horizon, one box per
    horizon, with the number of series improved annotated -- the same
    replication-count quantity the tables report, so the figure cannot tell a
    different story from the text. Right: the headroom of the level model at
    the same horizons. If the paper's mechanism is right, the two panels move
    together: persistence degrades as the horizon grows, the level model's
    shortfall against it changes, and the gain follows.
    """
    if "horizon" not in eff.columns:
        return None
    hs = sorted(eff["horizon"].dropna().unique())
    if len(hs) < 2:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))
    ax = axes[0]
    data = [eff.loc[eff.horizon == h, y].dropna().values for h in hs]
    bp = ax.boxplot(data, widths=0.55, showfliers=False, patch_artist=True,
                    medianprops=dict(color="black", lw=1.4))
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(PALETTE[i % len(PALETTE)])
        patch.set_alpha(0.35)
        patch.set_edgecolor("0.3")
    for i, v in enumerate(data, 1):
        if len(v):
            ax.scatter(np.full(len(v), i) + np.random.default_rng(0)
                       .normal(0, 0.055, len(v)), v, s=9, alpha=0.5,
                       color=PALETTE[(i - 1) % len(PALETTE)], zorder=3)
            ax.annotate(f"{int((v > 0).sum())}/{len(v)}", (i, 1.0),
                        xycoords=("data", "axes fraction"),
                        ha="center", va="bottom", fontsize=8)
    ax.axhline(0, color="0.3", lw=1.0)
    ax.set_xticks(range(1, len(hs) + 1))
    ax.set_xticklabels([f"H={int(h)}" for h in hs])
    ax.set_ylabel(y)
    ax.set_title("Per-series gain", fontsize=9)

    ax = axes[1]
    for i, (key, sub) in enumerate(eff.groupby("dataset", sort=False)):
        med = [sub.loc[sub.horizon == h, x].median() for h in hs]
        ax.plot(range(len(hs)), med, marker=MARKERS[i % len(MARKERS)],
                color=PALETTE[i % len(PALETTE)], lw=1.4, ms=5, label=key)
    ax.axhline(1.0, color="0.3", lw=1.0, ls=":")
    ax.set_xticks(range(len(hs)))
    ax.set_xticklabels([f"H={int(h)}" for h in hs])
    ax.set_ylabel("median " + x)
    ax.set_title("Level-model headroom", fontsize=9)
    ax.legend(fontsize=7.5, ncol=1)

    return _save(fig, out, "figE6_horizon")


def _e7_reliability(ax, curve):
    """Empirical against nominal coverage, global and shock-only on one axes.

    Drawing both scopes together is what makes the finding legible: the same
    model is close to calibrated on ordinary targets and far from it on shocks,
    which is a sharper statement than either curve alone. A point below the
    diagonal is an interval that covers less often than it claims.
    """
    ax.plot([0, 1], [0, 1], color="0.45", lw=1.0, ls=(0, (4, 3)), zorder=1,
            label="perfect calibration")
    for i, (key, sub) in enumerate(curve.groupby("dataset", sort=False)):
        c = PALETTE[i % len(PALETTE)]
        g = sub[sub.Scope == "Global"].sort_values("nominal")
        if len(g):
            ax.plot(g.nominal, g.empirical, color=c, lw=1.6,
                    marker=MARKERS[i % len(MARKERS)], ms=3.5, label=key)
        k = sub[sub.Scope == "Shock-only"].sort_values("nominal")
        if len(k):
            ax.plot(k.nominal, k.empirical, color=c, lw=1.4, ls=":", alpha=0.9)
    ax.set_xlabel("nominal coverage of the central interval")
    ax.set_ylabel("empirical coverage\n(below the dashed line: over-confident)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=7.0, frameon=False,
              handlelength=1.8, borderaxespad=0.2)


def _e7_discrimination(ax, table):
    """The two statistics the miscalibration does not invalidate.

    Both are rank-based, so they measure whether sigma ORDERS the targets
    correctly regardless of whether its scale is right -- and ordering is all
    the risk-conditioned rule of stage S6 consumes.
    """
    if table is None or not len(table):
        return False
    t = table[table.Scope == "Global"].copy()
    y = np.arange(len(t))
    h = 0.38
    ax.barh(y + h / 2, t["Spearman(sigma,|e|)"], height=h,
            color=PALETTE[0], label=r"Spearman($\hat\sigma$, |error|)")
    if "AUC(sigma; shock)" in t:
        ax.barh(y - h / 2, t["AUC(sigma; shock)"] - 0.5, height=h,
                color=PALETTE[1], label=r"AUC($\hat\sigma$; shock) $-$ 0.5")
    ax.axvline(0, color="0.35", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(t["dataset"], fontsize=8)
    ax.set_xlabel("rank statistic (0 = no information)")
    # the top row is whichever dataset sorts last, and both statistics are
    # bounded above by 0.5, so a little right margin always leaves the
    # upper-right corner free for the key
    xhi = max(0.05, float(np.nanmax([t["Spearman(sigma,|e|)"].max(),
                                     (t.get("AUC(sigma; shock)",
                                            pd.Series([0.5])).max() - 0.5)])))
    ax.set_xlim(min(0.0, ax.get_xlim()[0]), xhi * 1.55)
    ax.legend(loc="upper right", fontsize=7.5, frameon=False,
              handlelength=1.4, borderaxespad=0.3)
    return True


def fig_e7_calibration(out, curve, table=None, subcaptions=True, panel=None,
                       name=None):
    """Reliability of the S5 predictive distribution, and what still works.

    ``curve`` is ``calibration_curve.csv``; ``table`` is
    ``paper_ext_table_calibration.csv``.

    ``panel`` selects what is drawn. ``None`` draws both panels side by side
    with their own subcaptions, which is the browsing version. ``"a"`` and
    ``"b"`` draw one panel each as a separate file, so that a paper can place
    them with the typesetting system's own subfigure labels; there the
    subcaption belongs to LaTeX, not to the image, and ``subcaptions=False``
    keeps the image from carrying a second copy of it.
    """
    if curve is None or not len(curve):
        return None
    if panel in ("a", "b"):
        fig, ax = plt.subplots(figsize=(3.5, 3.4))
        if panel == "a":
            _e7_reliability(ax, curve)
            if subcaptions:
                _subcaption(ax, "(a) reliability: all targets (solid) vs "
                                "shocks (dotted)")
        else:
            if not _e7_discrimination(ax, table):
                plt.close(fig)
                return None
            if subcaptions:
                _subcaption(ax, r"(b) does $\hat\sigma$ order the targets?")
        return _save(fig, out,
                     name or f"figE7{panel}_uncertainty_calibration")

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.5))
    _e7_reliability(axes[0], curve)
    if subcaptions:
        _subcaption(axes[0],
                    "(a) reliability: all targets (solid) vs shocks (dotted)")
    if _e7_discrimination(axes[1], table) and subcaptions:
        _subcaption(axes[1], r"(b) does $\hat\sigma$ order the targets?")
    return _save(fig, out, name or "figE7_uncertainty_calibration")


def fig_e8_prospective_headroom(out, eff, hval="Val headroom (MASE-1)",
                                htest="S1 headroom (MASE-1)",
                                gain="Delta gain (%)"):
    """Headroom measured before the test period, against the test-period gain.

    The left panel is the whole argument. Its x axis is computed on the
    held-out monitoring slice and its y axis on the test period, so nothing is
    shared between them; the association that survives here cannot be produced
    by the common level-model error that the pooled test-period version is
    open to. The vertical line at 1 is the point where the level model stops
    beating a no-change forecast, which is the threshold the screening rule
    uses.

    The right panel says how much is lost by measuring headroom early: if the
    development-period estimate tracked the test-period one exactly, the points
    would sit on the identity line.
    """
    if eff is None or not len(eff) or hval not in eff.columns:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6))
    groups = list(eff.groupby("dataset", sort=False))

    ax = axes[0]
    ax.axhline(0, color="0.35", lw=1.0)
    ax.axvline(1.0, color="0.55", lw=1.0, ls=(0, (4, 3)))
    for i, (key, sub) in enumerate(groups):
        ax.scatter(sub[hval], sub[gain], s=34, alpha=0.85,
                   color=PALETTE[i % len(PALETTE)],
                   marker=MARKERS[i % len(MARKERS)], edgecolor="white",
                   linewidth=0.6, label=key)
    ax.set_xlabel("headroom on the held-out monitoring slice")
    ax.set_ylabel(r"test-period $\Delta$-series gain (%)")
    _subcaption(ax, "(a) predictor and outcome share no observation")
    lo, hi = float(eff[gain].min()), float(eff[gain].max())
    ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.24 * (hi - lo))
    ax.annotate("level model worse than no-change  " + r"$\rightarrow$",
                xy=(1.04, 0.975), xycoords=("data", "axes fraction"),
                fontsize=7.5, color="0.30", va="top", ha="left")
    ax.legend(loc="lower right", fontsize=7.5, frameon=False)

    ax = axes[1]
    both = eff[[hval, htest]].dropna()
    if len(both):
        m = float(min(both.min())), float(max(both.max()))
        ax.plot(m, m, color="0.45", lw=1.0, ls=(0, (4, 3)))
    for i, (key, sub) in enumerate(groups):
        ax.scatter(sub[hval], sub[htest], s=34, alpha=0.85,
                   color=PALETTE[i % len(PALETTE)],
                   marker=MARKERS[i % len(MARKERS)], edgecolor="white",
                   linewidth=0.6)
    ax.set_xlabel("headroom, monitoring slice")
    ax.set_ylabel("headroom, test period")
    _subcaption(ax, "(b) how well the early estimate tracks it")
    return _save(fig, out, "figE8_prospective_headroom")
