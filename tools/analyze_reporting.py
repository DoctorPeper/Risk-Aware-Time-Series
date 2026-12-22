"""Absolute errors, paired effect estimates with uncertainty, per-network costs
(reviewer 1, point 12).

The manuscript reports scale-free ratios almost everywhere.  The reviewer asks
for the absolute quantities behind them, for paired effect estimates with
uncertainty rather than bare significance, and for the decision costs broken out
by network.  All three are re-aggregation of existing artifacts.

A unit caveat that has to be stated with any absolute number.  Each dataset
carries its own `scale` divisor applied to the raw level, and all four are
labelled "GB":

    kospo_daily      scale = 1
    abilene_hourly   scale = 1e9
    cesnet_hourly    scale = 1e9
    geant_hourly     scale = 8888.89

So "GB" denotes four different conversions and absolute errors are NOT
comparable across networks.  geant's 8888.89 in particular needs explaining in
the text.  This tool prints the scale beside every absolute figure rather than
presenting one shared unit.

Effect estimates follow the paper's cumulative-ladder rule: each stage is
compared with the one immediately before it.  Differences are paired by seed, so
the interval reflects the contrast and not the level.  Equal-network weighting is
reported beside the pooled mean, because 10 seeds on 4 networks pooled is 40
numbers from 4 sources (see `dependence-findings.md`).

Outputs (--out results/ext_full/reporting):
  absolute_errors.csv        per network x stage, display units
  paired_effects.csv         per network and pooled, with 95% CI
  per_network_costs.csv      decision cost by network, ratio and method
  table_absolute_errors.tex  LaTeX for the main table

Usage
  python tools/analyze_reporting.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PAIRS = [("S1", "S2"), ("S2", "S3"), ("S3", "S4"), ("S4", "S5"), ("S5", "S6")]
METRICS = ["MAE", "Shock MAE", "MASE-1", "Shock MASE-1"]


def ci(x, conf=0.95):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2 or np.std(x) == 0:
        return float(np.mean(x)) if len(x) else np.nan, np.nan, np.nan, np.nan
    m = float(np.mean(x))
    h = float(stats.t.ppf(0.5 + conf / 2, len(x) - 1)
              * np.std(x, ddof=1) / np.sqrt(len(x)))
    p = float(stats.ttest_1samp(x, 0.0).pvalue)
    return m, m - h, m + h, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ladder",
                    default="results/ext_full/crossdataset/raw_ladder_perseed.csv")
    ap.add_argument("--costs",
                    default="results/ext_full/cost_controls/cost_controls_perseed.csv")
    ap.add_argument("--out", default="results/ext_full/reporting")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from src.datasets import DATASETS
    meta = {k: (s.scale, s.unit, s.label) for k, s in DATASETS.items()}

    d = pd.read_csv(a.ladder)
    d = d[(d.horizon == 1) & (d.tau == 2.0)]

    # ---------------------------------------------------- absolute errors ---
    rows = []
    for (ds, st), g in d.groupby(["dataset", "Stage"]):
        scale, unit, label = meta.get(ds, (np.nan, "?", ds))
        r = dict(dataset=ds, label=label, Stage=st, n_seeds=g.seed.nunique(),
                 unit=unit, scale=scale, N=float(g.N.mean()),
                 shock_N=float(g["Shock N"].mean()))
        for m in METRICS:
            r[f"{m} mean"] = float(g[m].mean())
            r[f"{m} sd"] = float(g[m].std())
        rows.append(r)
    absr = pd.DataFrame(rows).sort_values(["dataset", "Stage"])
    absr.to_csv(os.path.join(a.out, "absolute_errors.csv"), index=False)

    print("=" * 104)
    print("ABSOLUTE ERRORS, display units (mean +/- sd over seeds)")
    print("=" * 104)
    for ds, g in absr.groupby("dataset"):
        scale, unit, label = meta[ds]
        print(f"\n{label}   unit {unit}, scale divisor {scale:g}   "
              f"N={g.N.iloc[0]:.0f} targets, shock N={g.shock_N.iloc[0]:.0f}")
        t = g.set_index("Stage")[["MAE mean", "MAE sd",
                                  "Shock MAE mean", "Shock MAE sd"]]
        print(t.to_string(float_format=lambda v: f"{v:.4g}"))
    print("\n  The four scale divisors differ (1, 1e9, 8888.89, 1e9) while all "
          "four are labelled GB,\n  so these magnitudes are not comparable "
          "across networks. State the scale with the unit.")

    # ---------------------------------------- paired cumulative effects ----
    recs = []
    piv = d.pivot_table(index=["dataset", "seed"], columns="Stage",
                        values=METRICS)
    for m in METRICS:
        for prev, cur in PAIRS:
            if (m, prev) not in piv.columns or (m, cur) not in piv.columns:
                continue
            delta = (piv[(m, cur)] - piv[(m, prev)]).dropna()
            rel = 100 * delta / piv[(m, prev)].loc[delta.index]
            for ds, idx in delta.groupby(level=0).groups.items():
                am, alo, ahi, ap_ = ci(delta.loc[idx])
                rm, rlo, rhi, rp = ci(rel.loc[idx])
                recs.append(dict(metric=m, step=f"{prev}->{cur}", scope=ds,
                                 n=len(idx), abs_mean=am, abs_lo=alo,
                                 abs_hi=ahi, abs_p=ap_, rel_mean=rm,
                                 rel_lo=rlo, rel_hi=rhi, rel_p=rp))
            # pooled over all 40 cells, and equal-network weighted
            am, alo, ahi, ap_ = ci(delta)
            rm, rlo, rhi, rp = ci(rel)
            recs.append(dict(metric=m, step=f"{prev}->{cur}", scope="POOLED",
                             n=len(delta), abs_mean=am, abs_lo=alo, abs_hi=ahi,
                             abs_p=ap_, rel_mean=rm, rel_lo=rlo, rel_hi=rhi,
                             rel_p=rp))
            per_net = rel.groupby(level=0).mean()
            em, elo, ehi, ep = ci(per_net)
            recs.append(dict(metric=m, step=f"{prev}->{cur}",
                             scope="EQUAL-NETWORK", n=len(per_net),
                             abs_mean=np.nan, abs_lo=np.nan, abs_hi=np.nan,
                             abs_p=np.nan, rel_mean=em, rel_lo=elo, rel_hi=ehi,
                             rel_p=ep))
    eff = pd.DataFrame(recs)
    eff.to_csv(os.path.join(a.out, "paired_effects.csv"), index=False)

    for m in ("MAE", "Shock MAE"):
        print("\n" + "=" * 104)
        print(f"PAIRED CUMULATIVE EFFECT on {m}, % change vs the preceding "
              f"stage (negative = better)")
        print("=" * 104)
        q = eff[(eff.metric == m) & (eff.scope.isin(["POOLED",
                                                     "EQUAL-NETWORK"]))]
        for _, r in q.iterrows():
            star = "*" if r.rel_p < 0.05 else " "
            print(f"  {r.step:9s} {r.scope:14s} {r.rel_mean:+7.3f}%  "
                  f"95% CI [{r.rel_lo:+7.3f}, {r.rel_hi:+7.3f}]  "
                  f"p {r.rel_p:.4g} {star}  (n={r.n})")

    # ------------------------------------------------- per-network costs ---
    if os.path.exists(a.costs):
        c = pd.read_csv(a.costs)
        pc = (c.groupby(["dataset", "scope", "ratio", "method"])
                .cost.agg(["mean", "std"]).reset_index())
        pc.to_csv(os.path.join(a.out, "per_network_costs.csv"), index=False)
        print("\n" + "=" * 104)
        print("PER-NETWORK DECISION COST, display units (mean over seeds)")
        print("=" * 104)
        keep = ["S5 plain", "S6 risk-conditioned", "conditional quantile",
                "persistence"]
        for scope in ("global", "shock"):
            print(f"\n-- {scope} --")
            t = pc[(pc.scope == scope) & (pc.method.isin(keep))]
            print(t.pivot_table(index=["dataset", "method"], columns="ratio",
                                values="mean")
                   .to_string(float_format=lambda v: f"{v:.4g}"))

    # ------------------------------------------------------------- LaTeX ---
    tex = os.path.join(a.out, "table_absolute_errors.tex")
    esc = lambda s: str(s).replace("_", r"\_").replace("&", r"\&")
    with open(tex, "w", encoding="utf-8") as fh:
        fh.write("% generated by tools/analyze_reporting.py -- do not edit\n")
        fh.write("\\begin{tabular}{@{}llrrrr@{}}\n\\toprule\n")
        fh.write("Network & Stage & MAE & Shock MAE & MASE-1 & "
                 "Shock MASE-1 \\\\\n\\midrule\n")
        prev = None
        for _, r in absr.iterrows():
            nm = "" if r.dataset == prev else esc(r.label)
            prev = r.dataset
            fh.write(f"{nm} & {r.Stage} & {r['MAE mean']:.4g} & "
                     f"{r['Shock MAE mean']:.4g} & {r['MASE-1 mean']:.4f} & "
                     f"{r['Shock MASE-1 mean']:.4f} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")

    print(f"\nwrote {a.out}/absolute_errors.csv, paired_effects.csv, "
          f"per_network_costs.csv, table_absolute_errors.tex")


if __name__ == "__main__":
    main()
