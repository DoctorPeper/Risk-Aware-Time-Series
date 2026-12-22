"""Does S6's cost benefit come from uncertainty or from the direction of the
predicted change? (reviewer 1, point 4)

The reviewer's hypothesis is specific and testable:

    "S6 shrinks the predicted change toward zero, so it lowers forecasts of
     increases and raises forecasts of decreases. Its benefit under a large
     underprediction penalty may therefore depend on the direction of predicted
     changes rather than on informative uncertainty."

Under an asymmetric cost with c_under > c_over, raising a forecast is cheap
insurance.  Shrinking toward zero raises every forecast whose predicted change
is negative, so a rule with no uncertainty information at all would still look
good on that subset.  The decisive split is therefore by the SIGN OF THE
PREDICTED CHANGE, not by the sign of the realized one -- the existing
direction table splits on the realized change and cannot answer this.

For each dump the evaluable test targets are split into predicted-increase
(plain_delta > 0) and predicted-decrease (plain_delta < 0) subsets, and the
asymmetric cost of each rule is computed within each.  The total change S6
makes against S5 is then decomposed into the two contributions, weighted by
subset size, so that the question "where does the benefit live" has a numeric
answer.

Two controls separate the mechanisms:
  constant shrinkage   the same contraction with no uncertainty input at all;
                       it keeps the direction effect and removes everything
                       else, so it is the direction-only null.
  shuffled uncertainty the contraction with the uncertainty ordering destroyed
                       but its distribution preserved.

Outputs (--out results/ext_full/direction):
  direction_perseed.csv   dataset x seed x ratio x scope x direction x rule
  direction_summary.csv   decomposition of the S6 - S5 change by direction

Usage
  python tools/analyze_direction.py
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

COST_RATIOS = (1, 2, 5, 10)
SHRINK_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 4)


def cost_vec(y, yhat, cr):
    e = y - yhat
    return cr * np.clip(e, 0, None) + np.clip(-e, 0, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-root", default="results/ext_full/crossdataset")
    ap.add_argument("--out", default="results/ext_full/direction")
    ap.add_argument("--perms", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    from run_uncertainty_calibration import _target_scale_nn
    scales, rows = {}, []

    for path in sorted(glob.glob(os.path.join(a.pred_root, "*",
                                              "preds_seed*.npz"))):
        key = os.path.basename(os.path.dirname(path))
        seed = int(re.search(r"preds_seed(\d+)\.npz$", path).group(1))
        d = np.load(path, allow_pickle=False)
        if "risk_level" not in d:
            continue
        if key not in scales:
            scales[key] = _target_scale_nn(key)
        s = scales[key]
        v = d["valid"].astype(bool)
        shock = d["shock"] == 1
        y, base, pdelta, w = (d["y_true_level"], d["base"], d["plain_delta"],
                              d["w"])
        plain, risk, sig = d["plain_level"], d["risk_level"], d["sigma"] * s

        for scope, smask in (("global", v), ("shock", v & shock)):
            # the oracle constant is chosen on the whole scope, then applied
            # within each direction, so the direction split cannot help it
            if smask.sum() < 5:
                continue
            for cr in COST_RATIOS:
                costs_c = [cost_vec(y[smask], (base + c * pdelta)[smask],
                                    cr).mean() for c in SHRINK_GRID]
                c_star = float(SHRINK_GRID[int(np.argmin(costs_c))])
                shrink = base + c_star * pdelta
                q = cr / (cr + 1.0)
                quant = base + pdelta + float(stats.norm.ppf(q)) * sig
                # uncertainty ordering destroyed, contraction kept
                shuf = np.zeros_like(risk)
                acc = np.zeros(len(risk))
                for _ in range(a.perms):
                    wp = w.copy()
                    wp[smask] = rng.permutation(w[smask])
                    acc += (base + (1 - wp) * pdelta)
                shuf = acc / a.perms

                for dname, dmask in (("predicted increase", smask & (pdelta > 0)),
                                     ("predicted decrease", smask & (pdelta < 0))):
                    n = int(dmask.sum())
                    if n == 0:
                        continue
                    r = dict(dataset=key, seed=seed, ratio=cr, scope=scope,
                             direction=dname, n=n, n_scope=int(smask.sum()),
                             shrink_c=c_star,
                             mean_shift_S6=float(np.mean(
                                 (risk - plain)[dmask])))
                    for nm, yh in (("S5 plain", plain),
                                   ("S6 risk-conditioned", risk),
                                   ("constant shrinkage", shrink),
                                   ("shuffled uncertainty", shuf),
                                   ("cost-optimal quantile", quant)):
                        r[nm] = float(cost_vec(y[dmask], yh[dmask], cr).mean())
                    rows.append(r)

    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(a.out, "direction_perseed.csv"), index=False)

    print("=" * 100)
    print("SHARE OF EVALUABLE TARGETS BY PREDICTED DIRECTION")
    print("=" * 100)
    sh = (per[per.ratio == 10].groupby(["scope", "direction"])
            .apply(lambda g: g.n.sum() / g.n_scope.sum(), include_groups=False))
    print(sh.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\n" + "=" * 100)
    print("MEAN SHIFT S6 APPLIES TO THE LEVEL FORECAST, display units")
    print("=" * 100)
    print(per[per.ratio == 10].pivot_table(index="dataset", columns="direction",
                                           values="mean_shift_S6")
          .to_string(float_format=lambda v: f"{v:+.4g}"))
    print("\n  Positive means the forecast is raised. Shrinking a negative "
          "predicted change\n  toward zero raises the forecast, which is cheap "
          "insurance when underprediction\n  is penalised -- the effect the "
          "reviewer asks us to separate from uncertainty.")

    # ---- decomposition of the S6 - S5 change, weighted by subset size ------
    recs = []
    for (ds, sd, cr, sc), g in per.groupby(["dataset", "seed", "ratio",
                                            "scope"]):
        tot = g.n.sum()
        base_cost = float((g["S5 plain"] * g.n).sum() / tot)
        rec = dict(dataset=ds, seed=sd, ratio=cr, scope=sc,
                   total_pct=100 * ((g["S6 risk-conditioned"] * g.n).sum() / tot
                                    - base_cost) / base_cost)
        for dname, part in g.groupby("direction"):
            contrib = float(((part["S6 risk-conditioned"] - part["S5 plain"])
                             * part.n).sum() / tot)
            rec[dname] = 100 * contrib / base_cost
        recs.append(rec)
    dec = pd.DataFrame(recs)
    dec.to_csv(os.path.join(a.out, "direction_summary.csv"), index=False)

    for sc in ("global", "shock"):
        print("\n" + "=" * 100)
        print(f"{sc.upper()}  decomposition of the S6 - S5 cost change (%), "
              f"by predicted direction")
        print("=" * 100)
        q = dec[dec.scope == sc].groupby("ratio")[
            ["total_pct", "predicted increase", "predicted decrease"]].mean()
        print(q.to_string(float_format=lambda v: f"{v:+.3f}"))
        for cr in COST_RATIOS:
            z = dec[(dec.scope == sc) & (dec.ratio == cr)]
            if z.empty:
                continue
            dec_part = z["predicted decrease"].mean()
            tot = z["total_pct"].mean()
            if abs(tot) > 1e-9:
                print(f"  kappa={cr:2d}: the predicted-decrease subset accounts "
                      f"for {100 * dec_part / tot:6.1f}% of the total change")

    print("\n" + "=" * 100)
    print("WITHIN EACH DIRECTION: cost vs S5 (%), kappa = 10, seed means")
    print("=" * 100)
    for sc in ("global", "shock"):
        print(f"\n-- {sc} --")
        z = per[(per.ratio == 10) & (per.scope == sc)]
        out = []
        for (dname, ds), g in z.groupby(["direction", "dataset"]):
            b = g["S5 plain"].to_numpy()
            row = dict(direction=dname, dataset=ds)
            for nm in ("S6 risk-conditioned", "constant shrinkage",
                       "shuffled uncertainty", "cost-optimal quantile"):
                row[nm] = 100 * np.mean((g[nm].to_numpy() - b) / b)
            out.append(row)
        o = pd.DataFrame(out)
        print(o.pivot_table(index="dataset", columns="direction",
                            values=["S6 risk-conditioned", "constant shrinkage",
                                    "cost-optimal quantile"])
               .to_string(float_format=lambda v: f"{v:+.1f}"))
    print(f"\nwrote {a.out}/direction_perseed.csv, direction_summary.csv")


if __name__ == "__main__":
    main()
