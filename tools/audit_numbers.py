"""
Re-derive every load-bearing number in the manuscript from the result files.

The paper claims that each of its numbers traces to an artifact rather than to
a transcription. This script is what makes that claim checkable: it recomputes
the numbers from `results/<root>/` and compares them against the values written
in the text. Run it after any re-run, before flipping `\\draftnumsfalse`.

    python tools/audit_numbers.py --results results/ext_full

Exit status is non-zero if any check fails, so it can gate a build.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FAILED = []
CHECKED = 0


def check(label, got, want, tol=None):
    """Compare a recomputed value against what the manuscript says."""
    global CHECKED
    CHECKED += 1
    if isinstance(want, str) or isinstance(got, str):
        ok = str(got) == str(want)
        shown = f"{got!r} vs {want!r}"
    else:
        # default tolerance: half a unit in the last quoted decimal place
        t = tol if tol is not None else abs(want) * 5e-3 + 1e-12
        ok = abs(got - want) <= t
        shown = f"{got:.6g} vs {want:.6g}"
    print(f"  {'ok  ' if ok else 'FAIL'}  {label:<58s} {shown}")
    if not ok:
        FAILED.append(label)


def series_row(rep, contrast, dataset):
    r = rep[(rep.Contrast == contrast) & (rep.dataset == dataset)]
    if not len(r):
        raise KeyError(f"{contrast} / {dataset}")
    return r.iloc[0]


def kn(row):
    return row["Improves in k/n series"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/ext_full")
    a = ap.parse_args()
    R = a.results

    def rd(*p):
        return pd.read_csv(os.path.join(R, *p))

    # ---------------------------------------------------- Delta by dataset
    print("\n[Sec. Delta representation] pooled Delta effect by network")
    ds = rd("crossdataset", "paper_ext_table_delta_by_dataset.csv").set_index("dataset")
    for key, want in [("kospo_daily", 66.3), ("geant_hourly", 12.8),
                      ("abilene_hourly", 1.7), ("cesnet_hourly", 3.1)]:
        got = float(ds.loc[key, "MAE reduction (%)"].split("±")[0])
        check(f"{key} MAE reduction (%)", got, want, tol=0.06)

    # ---------------------------------------------------- cross-series
    print("\n[Sec. Delta representation / loss / head] per-series replication")
    rep = rd("crossseries", "paper_ext_table_crossseries_replication.csv")
    D = "Delta-series (S2-S1), global MAE"
    DS = "Delta-series (S2-S1), shock-only MAE"
    L = "Shock-aware loss (S3-S2), global MAE"
    LS = "Shock-aware loss (S3-S2), shock-only MAE"
    H = "Shock-prob head (S4-S3), global MAE"
    HS = "Shock-prob head (S4-S3), shock-only MAE"

    r = series_row(rep, D, "ALL")
    check("Delta global ALL k/n", kn(r), "54/84")
    check("Delta global ALL sign p", r["Sign-test p"], 0.012, tol=5e-4)
    check("Delta global ALL Wilcoxon p", r["Wilcoxon p (gain != 0)"], 5.3e-4, tol=5e-5)
    check("Delta global ALL median (%)", r["Median gain (%)"], 1.33, tol=0.005)
    r = series_row(rep, D, "abilene_hourly")
    check("Delta global Abilene k/n", kn(r), "8/9")
    check("Delta global Abilene median (%)", r["Median gain (%)"], 7.28, tol=0.005)
    check("Delta global CESNET k/n", kn(series_row(rep, D, "cesnet_hourly")), "33/58")
    check("Delta global KOSPO k/n", kn(series_row(rep, D, "kospo_daily")), "5/7")

    r = series_row(rep, DS, "ALL")
    check("Delta shock ALL k/n", kn(r), "45/84")
    check("Delta shock ALL sign p", r["Sign-test p"], 0.586, tol=0.005)
    check("Delta shock ALL median (%)", r["Median gain (%)"], 0.873, tol=0.005)
    check("Delta shock GEANT k/n", kn(series_row(rep, DS, "geant_hourly")), "5/10")

    r = series_row(rep, LS, "ALL")
    check("Loss shock ALL k/n", kn(r), "66/84")
    check("Loss shock ALL sign p", r["Sign-test p"], 1.33e-7, tol=1e-8)
    check("Loss shock ALL Wilcoxon p", r["Wilcoxon p (gain != 0)"], 1.85e-7, tol=1e-8)
    check("Loss shock KOSPO k/n", kn(series_row(rep, LS, "kospo_daily")), "6/7")

    r = series_row(rep, L, "ALL")
    check("Loss global ALL k/n (improves)", kn(r), "18/84")   # 66/84 degrade
    check("Loss global ALL median (%)", r["Median gain (%)"], -0.821, tol=0.005)

    r = series_row(rep, HS, "ALL")
    check("Head shock ALL k/n", kn(r), "28/84")
    check("Head global ALL k/n (improves)",
          kn(series_row(rep, H, "ALL")), "28/84")             # 56/84 degrade

    # -------------------------------------- wrong-reference illustration
    print("\n[Sec. Ladder reference] head measured against S2 vs S3")
    eff = rd("crossseries", "per_series_effects.csv")
    k = eff[eff.dataset == "kospo_daily"]
    v2 = (k["Shock MAE_S2"] - k["Shock MAE_S4"]) / k["Shock MAE_S2"]
    v3 = (k["Shock MAE_S3"] - k["Shock MAE_S4"]) / k["Shock MAE_S3"]
    check("head vs S2 (wrong ref) KOSPO k/n", f"{int((v2 > 0).sum())}/{len(k)}", "3/7")
    check("head vs S3 (correct ref) KOSPO k/n", f"{int((v3 > 0).sum())}/{len(k)}", "0/7")

    # ---------------------------------------------------- headroom
    print("\n[Sec. What predicts the gain] headroom decomposition")
    dec = rd("crossseries", "heterogeneity_decomposition_delta_gain.csv") \
        .set_index("descriptor")
    hr = dec.loc["S1 headroom (MASE-1)"]
    check("headroom pooled rho", hr.pooled_rho, 0.220, tol=0.005)
    check("headroom within rho", hr.within_rho, 0.448, tol=0.005)
    check("headroom between rho", hr.between_rho, 1.00, tol=0.005)
    lag = dec.loc["Lag1 AC (level)"]
    check("lag1AC within rho", lag.within_rho, 0.126, tol=0.005)
    check("lag1AC between rho", lag.between_rho, 0.40, tol=0.005)
    wd = rd("crossseries", "heterogeneity_within_dataset_delta_gain.csv") \
        .set_index("dataset")
    for key, want in [("kospo_daily", 0.679), ("abilene_hourly", 0.367),
                      ("geant_hourly", 0.915), ("cesnet_hourly", -0.187)]:
        check(f"headroom rho within {key}", wd.loc[key, "spearman_rho"], want,
              tol=0.005)

    # ---------------------------------------------------- architectures
    print("\n[Sec. A third source of variation] architecture-level headroom")
    ah = rd("crossdataset", "arch_headroom_pooled.csv").iloc[0]
    check("arch cells", int(ah.cells), 20)
    check("arch pooled within rho", ah.spearman_within, 0.808, tol=0.005)
    per = rd("crossdataset", "paper_ext_table_arch_headroom.csv").set_index("dataset")
    check("KOSPO arch rho", per.loc["kospo_daily", "spearman"], 1.00, tol=0.005)
    check("GEANT arch rho", per.loc["geant_hourly", "spearman"], 0.90, tol=0.005)
    check("CESNET arch rho", per.loc["cesnet_hourly", "spearman"], 0.80, tol=0.005)
    check("Abilene arch rho", per.loc["abilene_hourly", "spearman"], 0.70, tol=0.005)
    check("KOSPO headroom min", per.loc["kospo_daily", "headroom_min"], 1.962, tol=0.005)
    check("KOSPO headroom max", per.loc["kospo_daily", "headroom_max"], 3.816, tol=0.005)
    check("KOSPO gain min (%)", per.loc["kospo_daily", "gain_min"], 57.4, tol=0.5)
    check("KOSPO gain max (%)", per.loc["kospo_daily", "gain_max"], 76.9, tol=0.5)

    # ---------------------------------------------------- NLinear control
    print("\n[Sec. Representation, not network] NLinear localization")
    d = rd("crossdataset", "raw_delta_effect_perseed.csv")
    k = d[(d.dataset == "kospo_daily") & (d.Model == "GRU")]
    n = d[(d.dataset == "kospo_daily") & (d.Model == "NLinear")]
    lvl = k["MAE | Original-series"].mean()
    dlt = k["MAE | Delta-series"].mean()
    nlin = n["MAE | Original-series"].mean()
    check("level GRU MAE", lvl, 162.0, tol=0.05)
    check("level GRU MASE-1", k["MASE-1 | Original-series"].mean(), 1.962, tol=0.005)
    check("Delta GRU MAE", dlt, 69.0, tol=0.05)
    check("Delta GRU MASE-1", k["MASE-1 | Delta-series"].mean(), 0.835, tol=0.005)
    check("NLinear-on-levels MAE", nlin, 91.9, tol=0.05)
    check("NLinear-on-levels MASE-1", n["MASE-1 | Original-series"].mean(), 1.114,
          tol=0.005)
    check("recovery fraction (%)", (lvl - nlin) / (lvl - dlt) * 100, 75.3, tol=0.5)

    # ---------------------------------------------------- horizons
    hp = os.path.join(R, "horizon")
    if os.path.isdir(hp):
        print("\n[Sec. Longer horizon] multi-horizon study")
        hd = rd("horizon", "paper_ext_table_horizon_delta.csv")
        hd["g"] = hd["MAE reduction (%)"].str.split("±").str[0].astype(float)
        idx = hd.set_index(["dataset", "horizon"])["g"]
        for key, h, want in [("kospo_daily", 1, 61.8), ("geant_hourly", 1, 10.5),
                             ("abilene_hourly", 1, 4.4), ("cesnet_hourly", 1, 1.5),
                             ("geant_hourly", 6, 0.9), ("kospo_daily", 6, 49.0),
                             ("abilene_hourly", 6, -0.9), ("kospo_daily", 24, 37.1),
                             ("geant_hourly", 24, -2.7), ("abilene_hourly", 24, -6.6),
                             ("cesnet_hourly", 24, 7.1)]:
            check(f"H={h} {key} MAE reduction (%)", idx.loc[(key, h)], want, tol=0.06)

        hs = rd("horizon", "paper_ext_table_horizon_series.csv")
        hs = hs[hs.dataset == "ALL"]
        g = hs[hs.Contrast.str.contains("global")].set_index("horizon")
        for h, want_kn, want_p in [(1, "51/84", 0.063), (6, "38/84", 0.445),
                                   (24, "54/84", 0.0116)]:
            check(f"H={h} per-series global k/n", g.loc[h, "Improves k/n"], want_kn)
            check(f"H={h} per-series global sign p", g.loc[h, "Sign test p"], want_p,
                  tol=max(want_p * 0.05, 1e-4))
        sh = hs[hs.Contrast.str.contains("shock")].set_index("horizon")
        for h, want_kn in [(1, "45/84"), (6, "37/84"), (24, "27/84")]:
            check(f"H={h} per-series shock k/n", sh.loc[h, "Improves k/n"], want_kn)

        hh = rd("horizon", "paper_ext_table_horizon_headroom.csv").set_index("horizon")
        for h, w_in, w_bt in [(1, 0.405, 1.00), (6, 0.270, -0.40), (24, 0.253, -0.60)]:
            check(f"H={h} headroom within rho", hh.loc[h, "within_rho"], w_in, tol=0.005)
            check(f"H={h} headroom between rho", hh.loc[h, "between_rho"], w_bt,
                  tol=0.005)
        ap_ = rd("horizon", "horizon_arch_headroom_pooled.csv").set_index("horizon")
        for h, want in [(1, 0.854), (6, 0.621), (24, 0.787)]:
            check(f"H={h} arch rho", ap_.loc[h, "spearman_within"], want, tol=0.005)

        lad = rd("horizon", "paper_ext_table_horizon_ladder.csv")
        lad["m1"] = lad["MASE-1"].str.split("±").str[0].astype(float)
        s1 = lad[lad.Stage == "S1"].set_index(["dataset", "horizon"])["m1"]
        for key, traj in [("kospo_daily", [2.007, 1.857, 1.568]),
                          ("abilene_hourly", [0.860, 0.602, 0.808]),
                          ("geant_hourly", [0.919, 0.977, 1.185]),
                          ("cesnet_hourly", [0.704, 0.617, 0.684])]:
            for h, want in zip((1, 6, 24), traj):
                check(f"H={h} {key} S1 headroom", s1.loc[(key, h)], want, tol=0.005)
        s2 = lad[lad.Stage == "S2"].set_index(["dataset", "horizon"])["m1"]
        for key, want in [("kospo_daily", 1.222), ("geant_hourly", 1.177)]:
            check(f"H=24 {key} S2 MASE-1 (>1)", s2.loc[(key, 24)], want, tol=0.005)

    # ---------------------------------------------------- operational
    op = os.path.join(R, "operational", "paper_ext_table_cost_replication.csv")
    if os.path.exists(op):
        print("\n[Sec. Decision-oriented evaluation] asymmetric cost")
        c = pd.read_csv(op).set_index(["Scope", "Cost ratio"])
        check("global 5:1 cheaper k/n",
              c.loc[("Global", "5:1"), "Risk cheaper in k/n datasets"], "4/4")
        check("global 10:1 cheaper k/n",
              c.loc[("Global", "10:1"), "Risk cheaper in k/n datasets"], "4/4")
        check("global 5:1 mean (%)",
              c.loc[("Global", "5:1"), "Mean relative change (%)"], -7.6, tol=0.05)
        check("global 10:1 mean (%)",
              c.loc[("Global", "10:1"), "Mean relative change (%)"], -8.7, tol=0.05)
        check("shock 1:1 mean (%)",
              c.loc[("Shock-only", "1:1"), "Mean relative change (%)"], 7.1, tol=0.05)
        check("shock 2:1 mean (%)",
              c.loc[("Shock-only", "2:1"), "Mean relative change (%)"], 3.9, tol=0.05)

    # ------------------------------------- all-series robustness (Study 2b)
    ga = os.path.join(R, "global_all_series",
                      "paper_ext_table_global_all_series.csv")
    if os.path.exists(ga):
        print("\n[Sec. Robustness] global contrast on every registered series")
        t = pd.read_csv(ga).set_index("Population")
        elig = [i for i in t.index if i.startswith("Shock-eligible")][0]
        check("eligible k/n", t.loc[elig, "Improves k/n"], "54/84")
        check("excluded k/n", t.loc["Excluded by the shock screen",
                                    "Improves k/n"], "22/25")
        check("all-series k/n", t.loc["All registered series",
                                      "Improves k/n"], "76/109")
        check("all-series sign p", t.loc["All registered series",
                                         "Sign test p"], 4.7e-5, tol=1e-6)
        check("all-series median (%)", t.loc["All registered series",
                                             "Median gain (%)"], 2.12, tol=0.005)
        hd = pd.read_csv(os.path.join(R, "global_all_series",
                                      "headroom_decomposition_all_series.csv")
                         ).set_index("population")
        check("headroom within rho, eligible", hd.loc["eligible", "within_rho"],
              0.448, tol=0.005)
        check("headroom within rho, all 109", hd.loc["all", "within_rho"],
              0.188, tol=0.005)

    # ------------------------------------ uncertainty quality (Study 4)
    cal = os.path.join(R, "calibration", "paper_ext_table_calibration.csv")
    if os.path.exists(cal):
        print("\n[Sec. Uncertainty quality] does sigma rank, and is it calibrated?")
        t = pd.read_csv(cal).set_index(["dataset", "Scope"])
        g = lambda k, c: t.loc[(k, "Global"), c]
        k = lambda key, c: t.loc[(key, "Shock-only"), c]
        for key, rho, auc, ratio in (
                ("abilene_hourly", 0.191, 0.802, 1.44),
                ("cesnet_hourly", 0.224, 0.921, 2.21),
                ("geant_hourly", 0.441, 0.678, 1.40),
                ("kospo_daily", 0.185, 0.509, 1.00)):
            n = key.split("_")[0]
            check(f"{n} rho(sigma,|e|)", g(key, "Spearman(sigma,|e|)"), rho,
                  tol=0.0005)
            check(f"{n} AUC(sigma; shock)", g(key, "AUC(sigma; shock)"), auc,
                  tol=0.0005)
            check(f"{n} sigma shock/normal",
                  g(key, "sigma ratio (shock/normal)"), ratio, tol=0.005)
        # the calibrated-scale claims: fine globally, over-confident on shocks
        for key, cov_g, sd_g, cov_s, sd_s in (
                ("abilene_hourly", 0.922, 1.02, 0.575, 2.69),
                ("cesnet_hourly", 0.964, 0.82, 0.597, 2.47),
                ("geant_hourly", 0.949, 0.97, 0.240, 3.63),
                ("kospo_daily", 0.902, 2.08, 0.150, 6.84)):
            n = key.split("_")[0]
            check(f"{n} global coverage 90%", g(key, "coverage 90%"), cov_g,
                  tol=0.0005)
            check(f"{n} global sd(z)", g(key, "z sd"), sd_g, tol=0.005)
            check(f"{n} shock coverage 90%", k(key, "coverage 90%"), cov_s,
                  tol=0.0005)
            check(f"{n} shock sd(z)", k(key, "z sd"), sd_s, tol=0.005)
        # "positive in all 40 network-seed combinations"
        con = pd.read_csv(os.path.join(R, "calibration",
                                       "calibration_consistency.csv"))
        cg = con[con.Scope == "Global"]
        col = "Spearman(sigma,|e|) > 0 in k/n"
        pos = sum(int(v.split("/")[0]) for v in cg[col])
        tot = sum(int(v.split("/")[1]) for v in cg[col])
        check("rho > 0 in k/n network-seed cells", f"{pos}/{tot}", "40/40")

    print(f"\n{CHECKED - len(FAILED)}/{CHECKED} checks passed")
    if FAILED:
        print("\nFAILED:")
        for f in FAILED:
            print("  -", f)
        print("\nThe manuscript disagrees with the artifacts. Fix the text (or "
              "re-run the stage), then re-run this check.")
        raise SystemExit(1)
    print("Every audited number in the manuscript traces to a result file.")


if __name__ == "__main__":
    main()
