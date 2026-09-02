"""
Decision-oriented evaluation across datasets (extension, Study 4).

v1's most carefully hedged claim is that risk-conditioned inference lowers
aggregate forecasting cost once under-prediction is penalized sufficiently more
than over-prediction, while making the shock-only subset *more* expensive. That
was established on one series of one dataset, so it could equally well have
been a property of that link. This driver recomputes it on every dataset in the
benchmark and reports whether the direction replicates.

Nothing is retrained: the ladder already dumped, per dataset and per seed, the
ground truth, the plain (S5) and risk-conditioned (S6) forecasts, the predicted
sigma and the realized risk weight. This script only scores them.

Metrics
-------
Asymmetric operational cost
    C = c_under * max(y - yhat, 0) + c_over * max(yhat - y, 0), swept over
    c_under : c_over in 1:1, 2:1, 5:1, 10:1. Reported globally and on the
    shock-only subset.

PAM, Prediction Adjustment Magnitude
    |Delta_risk - Delta_plain| = w * |mu|: how far the rule actually moved the
    forecast, split by predicted risk and by whether the target is a shock.

EPR, Extreme Prediction Rate
    Share of predicted Deltas whose magnitude exceeds the training-period shock
    threshold: how often the model still issues a shock-sized forecast after
    the rule has shrunk it.

Direction decomposition
    Shock events split into surges and drops. This is the check that settles
    whether "conservative" is safe: the baseline Delta_base = 0 shrinks the
    predicted change, so during a genuine surge it moves the forecast the wrong
    way and enlarges under-prediction, which is the expensive direction in
    capacity planning. The number has to be reported whichever way it comes out.

Usage:
    python run_operational_ext.py --pred-root results/crossdataset \
        --out results/operational_ext
"""
import argparse
import glob
import os
import re
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.datasets import resolve

COST_RATIOS = (1, 2, 5, 10)


def asymmetric_cost(y, yhat, c_under, c_over=1.0):
    e = y - yhat                                    # > 0 : under-prediction
    return float(np.mean(c_under * np.clip(e, 0, None)
                         + c_over * np.clip(-e, 0, None)))


def under_over(y, yhat):
    e = y - yhat
    u, o = e > 0, e < 0
    return {"Under-pred Rate (%)": float(u.mean() * 100),
            "Mean Under-shoot": float(e[u].mean()) if u.any() else 0.0,
            "Max Under-shoot": float(e[u].max()) if u.any() else 0.0,
            "Total Under-shoot": float(e[u].sum()) if u.any() else 0.0,
            "Mean Over-shoot": float((-e[o]).mean()) if o.any() else 0.0,
            "Total Over-shoot": float((-e[o]).sum()) if o.any() else 0.0}


def behaviour(d, thr):
    a = np.abs(d["risk_delta"] - d["plain_delta"])
    sig, sm = d["sigma"], d["shock"] == 1
    hi = sig >= np.quantile(sig, 0.9)
    p, r = np.abs(d["plain_delta"]), np.abs(d["risk_delta"])
    return {"PAM mean": float(a.mean()), "PAM median": float(np.median(a)),
            "PAM (top-decile sigma)": float(a[hi].mean()),
            "PAM (rest)": float(a[~hi].mean()),
            "PAM (shock targets)": float(a[sm].mean()) if sm.any() else np.nan,
            "PAM (normal targets)": float(a[~sm].mean()),
            "mean risk weight w": float(d["w"].mean()),
            "w (top-decile sigma)": float(d["w"][hi].mean()),
            "EPR plain (%)": float((p > thr).mean() * 100),
            "EPR risk (%)": float((r > thr).mean() * 100),
            "Extreme threshold": float(thr)}


def direction_split(d, valid):
    y, dy = d["y_true_level"], d["y_true_delta"]
    plain, risk = d["plain_level"], d["risk_level"]
    sm = (d["shock"] == 1) & valid
    out = []
    for kind, mask in (("Shock UP (surge)", sm & (dy > 0)),
                       ("Shock DOWN (drop)", sm & (dy < 0))):
        if mask.sum() == 0:
            continue
        ep, er = y[mask] - plain[mask], y[mask] - risk[mask]
        row = dict(Kind=kind, n=int(mask.sum()),
                   MAE_plain=float(np.abs(ep).mean()),
                   MAE_risk=float(np.abs(er).mean()),
                   under_plain=float(np.clip(ep, 0, None).sum()),
                   under_risk=float(np.clip(er, 0, None).sum()),
                   over_plain=float(np.clip(-ep, 0, None).sum()),
                   over_risk=float(np.clip(-er, 0, None).sum()))
        for cr in COST_RATIOS:
            row[f"cost{cr}_plain"] = cr * row["under_plain"] + row["over_plain"]
            row[f"cost{cr}_risk"] = cr * row["under_risk"] + row["over_risk"]
        out.append(row)
    return out


def load_dumps(pred_root):
    """(dataset, seed, npz) for every prediction dump under the run directory."""
    found = []
    for path in sorted(glob.glob(os.path.join(pred_root, "*", "preds_seed*.npz"))):
        key = os.path.basename(os.path.dirname(path))
        m = re.search(r"preds_seed(\d+)\.npz$", path)
        d = np.load(path, allow_pickle=False)
        if "risk_level" not in d:
            print(f"  skip {path}: no risk-conditioned forecast in the dump "
                  f"(the ladder was run without stage S6)")
            continue
        found.append((key, int(m.group(1)), d))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-root", default="results/crossdataset")
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--out", default="results/operational_ext")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dumps = load_dumps(args.pred_root)
    if not dumps:
        raise SystemExit(f"no prediction dumps under {args.pred_root}. Run "
                         f"run_crossdataset.py with --blocks ladder first.")
    print(f"{len(dumps)} prediction dumps from "
          f"{len({k for k, _, _ in dumps})} datasets")

    cost_rows, beh_rows, uo_rows, dir_rows = [], [], [], []
    for key, seed, d in dumps:
        spec = resolve(key)
        y = d["y_true_level"]
        valid = d["valid"].astype(bool) if "valid" in d else np.ones(len(y), bool)
        plain, risk = d["plain_level"], d["risk_level"]
        sm = (d["shock"] == 1) & valid
        # extreme-prediction threshold from the TRAINING Deltas only
        thr = args.tau * float(np.std(d["y_true_delta"][:int(len(y) * 0.8)]))

        for scope, mask in (("Global", valid), ("Shock-only", sm)):
            if mask.sum() == 0:
                continue
            for cr in COST_RATIOS:
                cost_rows.append(dict(
                    dataset=key, label=spec.label, seed=seed, Scope=scope,
                    CostRatio=f"{cr}:1", n=int(mask.sum()),
                    Plain=asymmetric_cost(y[mask], plain[mask], cr),
                    RiskCond=asymmetric_cost(y[mask], risk[mask], cr)))
            for name, pred in (("Plain", plain), ("RiskCond", risk)):
                r = dict(dataset=key, seed=seed, Scope=scope, Model=name)
                r.update(under_over(y[mask], pred[mask]))
                uo_rows.append(r)

        b = dict(dataset=key, label=spec.label, seed=seed,
                 gamma=float(d["gamma"]), tau_sigma=float(d["tau_sigma"]))
        b.update(behaviour(d, thr))
        beh_rows.append(b)
        for r in direction_split(d, valid):
            r.update(dataset=key, seed=seed)
            dir_rows.append(r)

    cost = pd.DataFrame(cost_rows)
    cost["Relative Change (%)"] = (cost.RiskCond - cost.Plain) / cost.Plain * 100
    beh, uo, dr = pd.DataFrame(beh_rows), pd.DataFrame(uo_rows), pd.DataFrame(dir_rows)
    for df, name in ((cost, "raw_cost"), (beh, "raw_behavior"),
                     (uo, "raw_underover"), (dr, "raw_direction")):
        df.to_csv(os.path.join(args.out, f"{name}_perseed.csv"), index=False)

    # ---- headline: cost change per dataset x cost ratio x scope -------------
    from scipy.stats import binomtest, wilcoxon

    rows = []
    for (key, scope, cr), q in cost.groupby(["dataset", "Scope", "CostRatio"],
                                            sort=False):
        try:
            p = wilcoxon(q.RiskCond.values, q.Plain.values).pvalue
        except ValueError:
            p = np.nan
        rows.append({"dataset": key, "Scope": scope, "Cost ratio": cr,
                     "seeds": len(q),
                     "Plain": q.Plain.mean(), "RiskCond": q.RiskCond.mean(),
                     "Relative change (%)": float(q["Relative Change (%)"].mean()),
                     "Risk cheaper in k/n seeds":
                         f"{int((q.RiskCond < q.Plain).sum())}/{len(q)}",
                     "Wilcoxon p": p})
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(args.out, "paper_ext_table_cost_by_dataset.csv"),
                   index=False)

    # ---- does the v1 direction replicate across datasets? ------------------
    rep = []
    for (scope, cr), q in summary.groupby(["Scope", "Cost ratio"], sort=False):
        cheaper = q["Relative change (%)"] < 0
        k, m = int(cheaper.sum()), len(q)
        rep.append({"Scope": scope, "Cost ratio": cr, "Datasets": m,
                    "Risk cheaper in k/n datasets": f"{k}/{m}",
                    "Sign-test p": binomtest(k, m, 0.5).pvalue if m else np.nan,
                    "Mean relative change (%)":
                        round(float(q["Relative change (%)"].mean()), 3),
                    "Per-dataset (%)": "; ".join(
                        f"{r['dataset']}:{r['Relative change (%)']:+.1f}"
                        for _, r in q.iterrows())})
    replication = pd.DataFrame(rep)
    replication.to_csv(os.path.join(args.out, "paper_ext_table_cost_replication.csv"),
                       index=False)

    # ---- conservative behaviour and the direction decomposition ------------
    bcols = ["PAM mean", "PAM (top-decile sigma)", "PAM (shock targets)",
             "mean risk weight w", "EPR plain (%)", "EPR risk (%)"]
    btab = beh.groupby(["dataset", "label"], sort=False)[bcols].mean().reset_index()
    btab.to_csv(os.path.join(args.out, "paper_ext_table_behaviour.csv"), index=False)

    if len(dr):
        g = dr.groupby(["dataset", "Kind"], sort=False).mean(
            numeric_only=True).reset_index()
        g["MAE change (%)"] = (g.MAE_risk - g.MAE_plain) / g.MAE_plain * 100
        g["under-shoot change (%)"] = ((g.under_risk - g.under_plain)
                                       / g.under_plain.replace(0, np.nan) * 100)
        g["over-shoot change (%)"] = ((g.over_risk - g.over_plain)
                                      / g.over_plain.replace(0, np.nan) * 100)
        g.to_csv(os.path.join(args.out, "paper_ext_table_shock_direction.csv"),
                 index=False)
    else:
        g = pd.DataFrame()

    pd.set_option("display.width", 220)
    print("\n" + "=" * 78)
    print("  ASYMMETRIC COST BY DATASET")
    print("=" * 78)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("\n" + "=" * 78)
    print("  DOES THE v1 DIRECTION REPLICATE?")
    print("=" * 78)
    print(replication.drop(columns=["Per-dataset (%)"]).to_string(index=False))
    for _, r in replication.iterrows():
        print(f"    {r['Scope']:11s} {r['Cost ratio']:5s}  {r['Per-dataset (%)']}")
    print("\n--- conservative-behaviour metrics ---")
    print(btab.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if len(g):
        print("\n--- shock events decomposed by direction ---")
        print(g[["dataset", "Kind", "n", "MAE change (%)",
                 "under-shoot change (%)", "over-shoot change (%)"]]
              .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nDone. Artifacts in {args.out}")


if __name__ == "__main__":
    main()
