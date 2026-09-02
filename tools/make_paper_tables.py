"""
Turn the extension's result CSVs into LaTeX tables the manuscript \\input's.

The v1 repository already writes every aggregated table twice -- under a code
name and under its manuscript number -- precisely so that a number in the paper
can be traced to the artifact that produced it. This script closes the last
gap: the LaTeX itself is generated, so no figure in the manuscript is ever
typed by hand from a CSV.

Each table is emitted as a standalone ``.tex`` fragment containing a single
``table`` environment with its own label, so the manuscript can place them
freely:

    \\input{tables/ext_tab_benchmark}

Running this before a compile is what guarantees the paper and the artifacts
agree. If a result file is missing the corresponding fragment is written as a
visible placeholder rather than silently skipped, so a half-finished run cannot
quietly produce a paper with a missing table.

Usage:
    python tools/make_paper_tables.py --results results/ext --out paper/tables
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ESCAPE = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
          "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
          "^": r"\textasciicircum{}"}


def esc(v):
    s = "" if v is None else str(v)
    if s == "nan":
        return "--"
    out = []
    for ch in s:
        out.append(ESCAPE.get(ch, ch))
    # keep the mathematical names readable in the typeset table
    return ("".join(out)
            .replace("Delta", r"$\Delta$")
            .replace("tau\\_sigma", r"$\tau_\sigma$")
            .replace("tau", r"$\tau$")
            .replace("gamma", r"$\gamma$"))


def fmt(v, prec=3):
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "--"
        if abs(v) >= 1000 or (v != 0 and abs(v) < 1e-3):
            return f"{v:.{prec}g}"
        return f"{v:.{prec}f}"
    return esc(v)


def to_latex(df, caption, label, cols=None, rename=None, prec=3,
             note=None, small=True, wide=False, tiny=False):
    """One table environment.

    ``wide`` emits ``table*``, the double-column float. IEEEtran's ``table`` is
    a SINGLE-column float: a table wider than one column does not shrink, it
    silently runs across the gutter and overprints the neighbouring column.
    Anything past roughly six narrow columns needs ``wide=True``.
    """
    d = df if cols is None else df[[c for c in cols if c in df.columns]]
    rename = rename or {}
    d = d.rename(columns=rename)
    # Headers supplied through `rename` are already LaTeX written by the
    # author of this file; escaping them again turns \% into \\% and
    # $\geq$ into \$\geq\$. Only auto-derived headers get escaped.
    literal = set(rename.values())
    align = "".join("r" if pd.api.types.is_numeric_dtype(d[c]) else "l"
                    for c in d.columns)
    env = "table*" if wide else "table"
    lines = [r"\begin{" + env + "}[!t]", r"\centering",
             r"\caption{" + caption + "}", r"\label{" + label + "}"]
    if tiny:
        lines.append(r"\scriptsize")
    elif small:
        lines.append(r"\footnotesize")
    lines += [r"\setlength{\tabcolsep}{4pt}",
              r"\begin{tabular}{" + align + "}", r"\toprule",
              " & ".join(c if c in literal else esc(c)
                        for c in d.columns) + r" \\", r"\midrule"]
    for _, row in d.iterrows():
        lines.append(" & ".join(fmt(v, prec) for v in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines.append(r"\vspace{2pt}")
        lines.append(r"\begin{minipage}{\linewidth}\footnotesize " + note
                     + r"\end{minipage}")
    lines.append(r"\end{" + env + "}")
    return "\n".join(lines) + "\n"


def placeholder(caption, label, source, wide=False):
    env = "table*" if wide else "table"
    return "\n".join([
        r"\begin{" + env + "}[!t]", r"\centering",
        r"\caption{" + caption + "}", r"\label{" + label + "}",
        r"\footnotesize",
        r"\fbox{\parbox{0.9\linewidth}{\textbf{MISSING RESULT FILE.} "
        r"Expected \texttt{" + esc(source) + r"}. Re-run the corresponding "
        r"stage of \texttt{run\_extension\_pipeline.py}.}}",
        r"\end{" + env + "}", ""])


def build(results, out):
    os.makedirs(out, exist_ok=True)
    made = []

    def read(*parts, alt=()):
        """First existing candidate. `alt` holds legacy filenames.

        The per-target artifact names changed once during development; reading
        the new name first and falling back keeps a table populated from an
        older results directory instead of silently emitting a placeholder.
        """
        cands = [os.path.join(results, *parts)]
        cands += [os.path.join(results, *a) for a in alt]
        for c in cands:
            if os.path.exists(c):
                return pd.read_csv(c), c
        return None, cands[0]

    def emit(name, df, source, **kw):
        tex = to_latex(df, **kw) if df is not None and len(df) \
            else placeholder(kw["caption"], kw["label"], source,
                             wide=kw.get("wide", False))
        path = os.path.join(out, f"{name}.tex")
        with open(path, "w", encoding="utf-8") as f:
            f.write(tex)
        made.append((name, df is not None and len(df) > 0, path))

    def emit_if_present(name, df, source, **kw):
        """Emit only when the artifact exists; otherwise skip without a trace.

        `emit` writes a visible placeholder for a missing table, which is right
        for the manuscript's own tables -- a compile then shows exactly which
        stage still has to be run. It is wrong for a supplementary analysis the
        manuscript never claims to report.
        """
        if df is not None and len(df):
            emit(name, df, source, **kw)

    # ---- Table: the benchmark ---------------------------------------------
    df, src = read("profile", "dataset_summary.csv")
    emit("ext_tab_benchmark", df, src,
         caption="Benchmark used in the extended study. Shock statistics use "
                 "$\\tau=2$ and the per-dataset main input window; shock "
                 "labels are estimated on the model-development period only.",
         label="tab:ext_benchmark",
         cols=["label", "resolution", "Series", "Obs per series",
               "Test windows", "Shock rate tau=2 (%)",
               "Test shocks tau=2 (total)", "Series with >=5 test shocks",
               "Artifacts interpolated"],
         rename={"label": "Dataset", "resolution": "Res.",
                 "Obs per series": "Obs.", "Test windows": "Test win.",
                 "Shock rate tau=2 (%)": "Shock rate (\\%)",
                 "Test shocks tau=2 (total)": "Test shocks",
                 "Series with >=5 test shocks": "Series $\\geq 5$",
                 "Artifacts interpolated": "Interp."},
         wide=True,
         note="``Interp.'' counts observations replaced by interpolation under "
              "the measurement-artifact rules of Section~III; those targets "
              "are excluded from every reported metric.")

    # ---- Table: shock targets by threshold --------------------------------
    df, src = read("profile", "threshold_screening.csv")
    thr_rename = {"label": "Dataset", "resolution": "Res."}
    if df is not None and len(df):
        df = df.pivot_table(index=["label", "resolution"], columns="tau",
                            values=["total_test_shocks", "series_ge5"])
        # total counts first, then the screening counts, each ordered by tau
        df = df[[("total_test_shocks", t) for t in sorted(df["total_test_shocks"])]
                + [("series_ge5", t) for t in sorted(df["series_ge5"])]]
        # Keep the pandas column names plain and put the LaTeX in `rename`:
        # headers supplied through `rename` bypass escaping, headers built here
        # would not, and "$\\tau$" would come out as "\\$\\$\\tau$\\$".
        plain = []
        for a, b in df.columns:
            key = (f"shocks tau {b:g}" if a == "total_test_shocks"
                   else f"series ge5 tau {b:g}")
            plain.append(key)
            thr_rename[key] = (f"S {b:g}" if a == "total_test_shocks"
                               else f"E {b:g}")
        df.columns = plain
        df = df.reset_index()
    emit("ext_tab_threshold_screen", df, src,
         caption="Evaluable shock-labelled test targets (left group) and the "
                 "number of series carrying at least five of them (right "
                 "group), as a function of the shock threshold $\\tau$.",
         label="tab:ext_threshold_screen", wide=True, tiny=True,
         rename=thr_rename,
         note="Column groups: ``S~$\\tau$'' is the total number of evaluable "
              "shock-labelled test targets at that threshold; ``E~$\\tau$'' is "
              "the number of series carrying at least five of them. No "
              "G\\'EANT series and one Abilene series clears five at any "
              "threshold when those traces are aggregated to one day.")

    # ---- Table: Delta-series effect by dataset ----------------------------
    df, src = read("crossdataset", "paper_ext_table_delta_by_dataset.csv")
    emit("ext_tab_delta_by_dataset", df, src,
         caption="Original-series versus $\\Delta$-series, pooled over the "
                 "window grid and over the architectures that do not "
                 "themselves implement the reformulation. Mean $\\pm$ "
                 "standard deviation over seeds.",
         label="tab:ext_delta_by_dataset", wide=True, tiny=True,
         cols=["dataset", "MAE | Original-series", "MAE | Delta-series",
               "MAE reduction (%)", "Shock MAE | Original-series",
               "Shock MAE | Delta-series", "Shock MAE reduction (%)",
               "n_seeds", "Delta better in k/n (model x seed)"],
         rename={"dataset": "Network", "n_seeds": "Seeds",
                 "MAE | Original-series": "MAE (orig)",
                 "MAE | Delta-series": "MAE ($\\Delta$)",
                 "MAE reduction (%)": "Reduction (\\%)",
                 "Shock MAE | Original-series": "Shock MAE (orig)",
                 "Shock MAE | Delta-series": "Shock MAE ($\\Delta$)",
                 "Shock MAE reduction (%)": "Shock reduction (\\%)",
                 "Delta better in k/n (model x seed)": "Better $k/n$"},
         note="MASE reductions are omitted: within a network MASE is MAE "
              "divided by a constant, so their relative change is identical to "
              "MAE's. The rightmost column counts architecture $\\times$ seed "
              "combinations in which the $\\Delta$-series representation "
              "actually reduced MAE, which is the quantity a replication "
              "claim rests on.")

    # ---- Table: the ladder -------------------------------------------------
    df, src = read("crossdataset", "paper_ext_table_ladder.csv")
    emit("ext_tab_ladder", df, src,
         caption="Component ladder S1--S6 on each dataset's primary series. "
                 "Mean $\\pm$ standard deviation over seeds.",
         label="tab:ext_ladder", wide=True,
         cols=["dataset", "Stage", "MAE", "MASE-1", "Shock MAE",
               "Shock MASE-1", "n_seeds"],
         rename={"dataset": "Network", "n_seeds": "Seeds"})

    # ---- Table: replication across datasets -------------------------------
    df, src = read("crossdataset", "paper_ext_table_replication.csv")
    emit("ext_tab_replication", df, src,
         caption="Does each component replicate across datasets? Each stage is "
                 "compared with the stage immediately preceding it.",
         label="tab:ext_replication", wide=True,
         cols=["Metric", "Stage", "Reference", "Datasets",
               "Improves in k/n datasets", "Sign-test p",
               "Mean relative change (%)"],
         rename={"Improves in k/n datasets": "Improves $k/n$",
                 "Sign-test p": "Sign test $p$",
                 "Mean relative change (%)": "Mean rel.\\ change (\\%)"})

    # ---- Table: cross-series replication ----------------------------------
    df, src = read("crossseries",
                   "paper_ext_table_crossseries_replication.csv")
    emit("ext_tab_crossseries", df, src,
         caption="Per-series replication of each component across every "
                 "evaluable series in the benchmark.",
         label="tab:ext_crossseries", wide=True, tiny=True,
         cols=["Contrast", "dataset", "series", "Improves in k/n series",
               "Sign-test p", "Median gain (%)", "IQR (%)",
               "Wilcoxon p (gain != 0)"],
         rename={"dataset": "Dataset", "series": "$n$ series",
                 "Improves in k/n series": "Improves $k/n$",
                 "Sign-test p": "Sign test $p$",
                 "Median gain (%)": "Median gain (\\%)",
                 "IQR (%)": "IQR (\\%)",
                 "Wilcoxon p (gain != 0)": "Wilcoxon $p$"})

    # ---- Table: heterogeneity regression (pre-specified two-descriptor) ---
    df, src = read("crossseries", "heterogeneity_core_delta_gain.csv",
                   alt=[("crossseries", "heterogeneity_regression_delta_gain.csv"),
                        ("crossseries", "heterogeneity_regression_delta.csv")])
    emit("ext_tab_heterogeneity", df, src,
         caption="Pre-specified OLS of the realized $\\Delta$-series MAE "
                 "reduction on standardized, pre-training series descriptors. "
                 "Each coefficient is the change in the gain, in percentage "
                 "points, per one standard deviation of that descriptor.",
         label="tab:ext_heterogeneity",
         rename={"term": "Descriptor", "beta": "$\\beta$",
                 "std err": "s.e.", "t": "$t$", "p": "$p$"},
         note="Series within a network are not independent, so these $p$ "
              "values rank the descriptors rather than calibrate evidence. "
              "Table~\\ref{tab:ext_decomposition} carries the test the claim "
              "rests on.")

    # ---- Table: within/between decomposition ------------------------------
    df, src = read("crossseries", "heterogeneity_decomposition_delta_gain.csv")
    emit("ext_tab_decomposition", df, src,
         caption="Within- versus between-network decomposition of each "
                 "descriptor's association with the realized $\\Delta$-series "
                 "gain. $\\rho_{\\text{within}}$ removes every "
                 "between-network difference and is the powered test.",
         label="tab:ext_decomposition", wide=True,
         cols=["descriptor", "n_series", "pooled_rho", "pooled_p",
               "within_rho", "within_p", "between_rho"],
         rename={"descriptor": "Descriptor", "n_series": "$n$",
                 "pooled_rho": "$\\rho_{\\text{pooled}}$",
                 "pooled_p": "$p$", "within_rho": "$\\rho_{\\text{within}}$",
                 "within_p": "$p$", "between_rho": "$\\rho_{\\text{between}}$"},
         note="A descriptor whose pooled correlation comes only from "
              "between-network offsets has an effective sample size of four, "
              "not thirty-eight; one that survives demeaning does not.")

    # ---- Table: headroom vs gain across architectures ---------------------
    df, src = read("crossdataset", "paper_ext_table_arch_headroom.csv")
    emit("ext_tab_arch_headroom", df, src,
         caption="Headroom versus realized $\\Delta$-series gain across "
                 "architectures, within each network. The data are held fixed "
                 "and only the model varies, so an association here cannot be "
                 "a property of the traffic.",
         label="tab:ext_arch_headroom", wide=True,
         cols=["dataset", "architectures", "headroom_min", "headroom_max",
               "gain_min", "gain_max", "spearman", "spearman_p"],
         rename={"dataset": "Network", "architectures": "Archs",
                 "headroom_min": "headroom min", "headroom_max": "max",
                 "gain_min": "gain min (\\%)", "gain_max": "max (\\%)",
                 "spearman": "$\\rho$", "spearman_p": "$p$"},
         note="NLinear is excluded: its original-series configuration already "
              "performs the reformulation, so its headroom is not that of a "
              "level model. Networks whose gain varies by less than three "
              "percentage points across architectures have no outcome "
              "variation to correlate.")

    # ---- Table: representation effect by architecture ---------------------
    df, src = read("crossdataset", "table_delta_effect_by_model.csv")
    emit("ext_tab_arch", df, src,
         caption="Original-series versus $\\Delta$-series by architecture, "
                 "averaged over the window grid. NLinear on the original "
                 "series already forecasts a change and reconstructs the "
                 "level, so it performs the reformulation with a single "
                 "linear layer.",
         label="tab:ext_arch", wide=True,
         cols=["dataset", "Model", "MAE | Original-series",
               "MAE | Delta-series", "MAE reduction (%)", "n_seeds"],
         rename={"dataset": "Network", "n_seeds": "Seeds",
                 "MAE | Original-series": "MAE (original)",
                 "MAE | Delta-series": "MAE ($\\Delta$)",
                 "MAE reduction (%)": "Reduction (\\%)"},
         note="A small gap between NLinear-on-levels and the $\\Delta$-series "
              "recurrent models means the reformulation, not the network, is "
              "producing the gain.")

    # ---- Table: threshold stability ---------------------------------------
    df, src = read("tau", "paper_ext_table_tau_stability.csv")
    if df is not None and len(df) and "Metric" in df.columns:
        # Forty rows is a full page. The sweep exists to answer whether the
        # SHOCK-region effects survive the threshold, and that is the metric
        # the results section quotes; the global-MAE rows are in the artifact.
        sub = df[df["Metric"] == "Shock MAE"]
        if len(sub):
            df = sub.drop(columns=["Metric"])
    emit("ext_tab_tau_stability", df, src,
         caption="Sign stability of each component's effect on SHOCK-REGION "
                 "MAE across shock thresholds "
                 "$\\tau \\in \\{1.5, 2.0, 2.5, 3.0\\}$. Each stage is "
                 "compared with the stage immediately preceding it.",
         label="tab:ext_tau_stability", wide=True,
         cols=["dataset", "Stage", "Improves at k/n thresholds",
               "Sign stable", "Relative change by tau (%)"],
         rename={"dataset": "Network",
                 "Improves at k/n thresholds": "Improves $k/n$",
                 "Sign stable": "Stable",
                 "Relative change by tau (%)": "Relative change by $\\tau$ (\\%)"},
         note="Magnitudes are expected to move with $\\tau$, because the subset "
              "they are computed on changes size; stability of sign is the "
              "meaningful criterion. The corresponding global-MAE rows are in "
              "\\texttt{tau\\_component\\_effects.csv}.")

    # ---- Table: operational cost ------------------------------------------
    df, src = read("operational", "paper_ext_table_cost_replication.csv")
    emit("ext_tab_cost", df, src,
         caption="Decision-oriented evaluation of risk-conditioned inference "
                 "under asymmetric under- and over-prediction costs. Negative "
                 "means the risk-conditioned forecast is cheaper.",
         label="tab:ext_cost", wide=True,
         cols=["Scope", "Cost ratio", "Datasets",
               "Risk cheaper in k/n datasets", "Sign-test p",
               "Mean relative change (%)"],
         rename={"Risk cheaper in k/n datasets": "Cheaper $k/n$",
                 "Sign-test p": "Sign test $p$",
                 "Mean relative change (%)": "Mean rel.\\ change (\\%)"})

    # ---- Table: multi-horizon, Delta effect by network and horizon --------
    df, src = read("horizon", "paper_ext_table_horizon_delta.csv")
    emit("ext_tab_horizon_delta", df, src,
         caption="Direct $H$-step-ahead forecasting: original-series versus "
                 "$\\Delta$-series by network and horizon, on the primary "
                 "series, pooled over architectures. The $H=1$ column is the "
                 "same experiment as Table~\\ref{tab:ext_delta_by_dataset} "
                 "restricted to the main window.",
         label="tab:ext_horizon_delta", wide=True,
         cols=["dataset", "horizon", "MAE reduction (%)",
               "Shock MAE reduction (%)",
               "Delta better in k/n (model x seed)", "n_seeds"],
         rename={"dataset": "Network", "horizon": "$H$", "n_seeds": "Seeds",
                 "MAE reduction (%)": "MAE reduction (\\%)",
                 "Shock MAE reduction (%)": "Shock MAE reduction (\\%)",
                 "Delta better in k/n (model x seed)":
                     "$\\Delta$ better $k/n$"},
         note="At horizon $H$ the $\\Delta$-series target is the $H$-step "
              "change $x_t - x_{t-H}$ and the MASE denominator is the $H$-step "
              "naive forecast, so headroom keeps its meaning at every horizon. "
              "NLinear is excluded from the pooled average for the reason "
              "given in Section~\\ref{sec:res-delta}.")

    # ---- Table: multi-horizon, per-series replication ----------------------
    df, src = read("horizon", "paper_ext_table_horizon_series.csv")
    if df is not None and "dataset" in df.columns:
        df = df[df["dataset"] == "ALL"]
    emit("ext_tab_horizon_series", df, src,
         caption="Per-series replication of the $\\Delta$-series effect at "
                 "each forecast horizon, pooled over all evaluable series.",
         label="tab:ext_horizon_series", wide=True,
         cols=["Contrast", "horizon", "series", "Improves k/n", "Sign test p",
               "Median gain (%)", "Wilcoxon p"],
         rename={"horizon": "$H$", "series": "Series",
                 "Improves k/n": "Improves $k/n$",
                 "Sign test p": "Sign test $p$",
                 "Median gain (%)": "Median gain (\\%)",
                 "Wilcoxon p": "Wilcoxon $p$"},
         note="Per-network rows are in "
              "\\texttt{paper\\_ext\\_table\\_horizon\\_series.csv}.")

    # ---- Table: multi-horizon, headroom decomposition ----------------------
    df, src = read("horizon", "paper_ext_table_horizon_headroom.csv")
    emit("ext_tab_horizon_headroom", df, src,
         caption="Does headroom still predict the $\\Delta$-series gain at "
                 "longer horizons? Within/between-network decomposition of the "
                 "rank correlation between the level model's headroom and the "
                 "realized gain, computed separately at each horizon.",
         label="tab:ext_horizon_headroom", wide=True,
         cols=["horizon", "n_series", "pooled_rho", "pooled_p", "within_rho",
               "within_p", "between_rho"],
         rename={"horizon": "$H$", "n_series": "Series",
                 "pooled_rho": "pooled $\\rho$", "pooled_p": "pooled $p$",
                 "within_rho": "within $\\rho$", "within_p": "within $p$",
                 "between_rho": "between $\\rho$"},
         note="The within column is the powered test: it removes every "
              "between-network difference and keeps only variation among "
              "series sharing a source.")

    # ---- Table: global contrast on every registered series -----------------
    df, src = read("global_all_series", "paper_ext_table_global_all_series.csv")
    emit("ext_tab_global_all_series", df, src,
         caption="Does the shock-eligibility screen select the series on which "
                 "the $\\Delta$-series representation helps? The global "
                 "contrast needs no shock subset, so it can be recomputed on "
                 "the series the screen excluded and on all registered series "
                 "together.",
         label="tab:ext_global_all", wide=True,
         cols=["Population", "Series", "Improves k/n", "Sign test p",
               "Median gain (%)", "Wilcoxon p"],
         rename={"Improves k/n": "Improves $k/n$",
                 "Sign test p": "Sign test $p$",
                 "Median gain (%)": "Median gain (\\%)",
                 "Wilcoxon p": "Wilcoxon $p$"},
         note="Only S1 and S2 are trained for the excluded series: they carry "
              "few or no evaluable shock targets, so their shock-region "
              "numbers would not be meaningful and are not computed.")

    # ---- Table: does the predicted uncertainty mean anything? ---------------
    df, src = read("calibration", "paper_ext_table_calibration.csv")
    if df is not None and "Scope" in df.columns:
        df = df[df["Scope"].isin(["Global", "Shock-only"])]
    emit("ext_tab_calibration", df, src,
         caption="Diagnostics for the predictive distribution of stage $S_5$, "
                 "computed post hoc on the stored forecasts of every network "
                 "and seed. $\\rho$ and the AUC are rank statistics and so are "
                 "unaffected by the scale of $\\hat\\sigma$; the coverage and "
                 "$\\mathrm{sd}(z)$ columns test its scale directly.",
         label="tab:ext_calibration", wide=True,
         cols=["label", "Scope", "n", "Spearman(sigma,|e|)",
               "AUC(sigma; shock)", "sigma ratio (shock/normal)", "z sd",
               "coverage 90%", "coverage 95%", "NLL gain (nats/target)"],
         rename={"label": "Network", "n": "$n$",
                 "Spearman(sigma,|e|)": "$\\rho(\\hat\\sigma,|e|)$",
                 "AUC(sigma; shock)": "AUC$(\\hat\\sigma;\\,\\mathrm{shock})$",
                 "sigma ratio (shock/normal)":
                     "$\\bar{\\sigma}_{\\mathrm{shock}}/\\bar{\\sigma}_{\\mathrm{normal}}$",
                 "z sd": "$\\mathrm{sd}(z)$",
                 "coverage 90%": "Cov. 90\\%", "coverage 95%": "Cov. 95\\%",
                 "NLL gain (nats/target)": "NLL gain"},
         note="$z_t=(y_t-\\hat\\mu_t)/\\hat\\sigma_t$; a correctly scaled "
              "Gaussian gives $\\mathrm{sd}(z)=1$ and coverage equal to the "
              "nominal level, so values below the nominal level are "
              "over-confidence. The NLL gain is measured against a "
              "homoscedastic reference whose constant variance is fitted on "
              "the evaluation targets themselves, which makes it a "
              "conservative comparison.")

    # ---- Supplementary: headroom measured before the test period ------------
    # Not a manuscript table. `emit_if_present` skips it silently when the
    # supplementary study has not been run, rather than writing a placeholder
    # that would read as a missing stage of the paper.
    df, src = read("prospective", "prospective_correlations.csv")
    emit_if_present("ext_tab_prospective_headroom", df, src,
         caption="Is the headroom association an artifact of a shared "
                 "baseline? The first row estimates headroom on the held-out "
                 "monitoring slice and pairs it with the test-period gain, so "
                 "predictor and outcome have no observation in common; the "
                 "second is the same correlation with both quantities taken "
                 "from the test period.",
         label="tab:ext_prospective", wide=True,
         cols=["pairing", "n_series", "pooled_rho", "pooled_p", "within_rho",
               "within_p", "between_rho"],
         rename={"pairing": "Pairing", "n_series": "Series",
                 "pooled_rho": "pooled $\\rho$", "pooled_p": "pooled $p$",
                 "within_rho": "within $\\rho$", "within_p": "within $p$",
                 "between_rho": "between $\\rho$"},
         note="The within column removes every between-network difference and "
              "keeps only variation among series sharing a source.")

    # ---- Supplementary: screening on development data alone -----------------
    df, src = read("prospective", "prospective_decision_rule.csv")
    emit_if_present("ext_tab_prospective_screen", df, src,
         caption="Applying the headroom rule as a deployment-time screen. The "
                 "threshold is applied to headroom measured on the monitoring "
                 "slice; the columns to its right report what the selected and "
                 "rejected series then did on the test period.",
         label="tab:ext_prospective_screen", wide=True,
         cols=["H_val threshold", "selected", "rejected",
               "precision (selected that improved)",
               "base rate (all series improve)",
               "median gain | selected (%)", "median gain | rejected (%)",
               "Mann-Whitney p (selected > rejected)"],
         rename={"H_val threshold": "$\\mathcal{H}^{\\mathrm{val}}>$",
                 "selected": "Sel.", "rejected": "Rej.",
                 "precision (selected that improved)": "Precision",
                 "base rate (all series improve)": "Base rate",
                 "median gain | selected (%)": "Median gain, sel. (\\%)",
                 "median gain | rejected (%)": "Median gain, rej. (\\%)",
                 "Mann-Whitney p (selected > rejected)": "MW $p$"},
         note="Precision is the share of selected series that actually "
              "improved on the test period; it is informative only against "
              "the base rate beside it, which is the share of all series that "
              "improved.")
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/ext")
    ap.add_argument("--out", default="paper/tables")
    args = ap.parse_args()
    made = build(args.results, args.out)
    print(f"{sum(1 for _, ok, _ in made if ok)}/{len(made)} tables populated "
          f"-> {args.out}")
    for name, ok, path in made:
        print(f"  {'OK     ' if ok else 'MISSING'} {name}")
    missing = [n for n, ok, _ in made if not ok]
    if missing:
        print("\nThe missing tables are written as visible placeholders, so a "
              "compile will show exactly which stage still has to be run.")


if __name__ == "__main__":
    main()
