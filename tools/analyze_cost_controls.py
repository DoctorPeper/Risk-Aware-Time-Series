"""Controls for the decision-cost claim (reviewer 1, point 4).

The paper reports that risk-conditioned inference (S6) lowers an asymmetric
operational cost

    C = c_under * max(y - yhat, 0) + c_over * max(yhat - y, 0),

swept over c_under : c_over in 1:1, 2:1, 5:1, 10:1, against the plain S5 mean
forecast.  The reviewer's objection is that no control establishes that the
mechanism is what produces the gain, and that
``select_risk_params(..., criterion="MAE")`` tunes gamma and tau_sigma on
GLOBAL MAE -- a symmetric criterion -- while the claim is about asymmetric
cost.  Both are true of the code.

Five controls, all computed post hoc from the 40 prediction dumps; no model is
refitted.

  persistence         yhat = base (the no-change forecast).  If S6 does not
                      beat this, nothing else matters.
  shrinkage (oracle)  yhat = base + c * plain_delta for the single constant c
                      that minimises the cost ON THE TEST PERIOD ITSELF.  This
                      is an upper bound on any constant shrinkage, not an
                      honest forecaster: S6 beating it is strong, S6 losing to
                      it is decisive.  c = 1 recovers S5, c = 0 persistence,
                      so the grid nests both.
  shrinkage (LOSO)    the same constant, chosen on the OTHER seeds of the same
                      dataset.  All seeds share one test period, so this holds
                      out the model fit, not the data -- a strict
                      validation-tuned constant needs validation-period dumps,
                      which the released artifacts do not contain.
  shuffled sigma      the risk rule applied with the uncertainty ordering
                      destroyed.  Because risk_delta == (1 - w) * plain_delta
                      holds exactly in the dumps, and w is a pointwise monotone
                      function of normalised sigma, permuting w is exactly
                      equivalent to permuting sigma and renormalising with the
                      same validation reference.  Averaged over --perms draws.
  conditional quantile  the textbook cost-optimal point forecast under this
                      loss: the q-th predictive quantile with
                      q = c_under / (c_under + c_over).  Under the model's own
                      Gaussian predictive law that is
                      base + plain_delta + sigma_level * Phi^-1(q).
                      This is the benchmark S6 has to beat to be worth having;
                      cf. Gneiting (2011), JASA 106(494):746-762.

Outputs (--out results/ext_full/cost_controls):
  cost_controls_perseed.csv   one row per dataset x seed x ratio x scope x method
  cost_controls_summary.csv   seed means and paired % change against S5
  cost_controls_tests.csv     paired t-tests of each control against S6

Usage
  python tools/analyze_cost_controls.py
  python tools/analyze_cost_controls.py --perms 200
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


def cost(y, yhat, cr):
    e = y - yhat
    return float(np.mean(cr * np.clip(e, 0, None) + np.clip(-e, 0, None)))


def target_scale(key):
    """sigma is in standardised Delta units; this is the factor to level units."""
    from run_uncertainty_calibration import _target_scale_nn
    return _target_scale_nn(key)


def load_dumps(root):
    out = []
    for path in sorted(glob.glob(os.path.join(root, "*", "preds_seed*.npz"))):
        key = os.path.basename(os.path.dirname(path))
        m = re.search(r"preds_seed(\d+)\.npz$", path)
        d = np.load(path, allow_pickle=False)
        if "risk_level" not in d:
            continue
        out.append((key, int(m.group(1)), d))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-root", default="results/ext_full/crossdataset")
    ap.add_argument("--out", default="results/ext_full/cost_controls")
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    dumps = load_dumps(a.pred_root)
    if not dumps:
        raise SystemExit(f"no usable dumps under {a.pred_root}")
    print(f"dumps: {len(dumps)}")
    scales = {}

    # ---- per-dump, per-ratio, per-scope costs for every method -------------
    rows = []
    for key, seed, d in dumps:
        if key not in scales:
            scales[key] = target_scale(key)
            print(f"  {key}: sigma -> level scale {scales[key]:.6g}")
        s = scales[key]
        v = d["valid"].astype(bool)
        y = d["y_true_level"]
        base, pdelta, w, sig = d["base"], d["plain_delta"], d["w"], d["sigma"]
        plain, risk = d["plain_level"], d["risk_level"]
        shock = (d["shock"] == 1)

        for scope, mask in (("global", v), ("shock", v & shock)):
            if mask.sum() == 0:
                continue
            yv = y[mask]
            cand = {
                "S5 plain": plain[mask],
                "S6 risk-conditioned": risk[mask],
                "persistence": base[mask],
            }
            for cr in COST_RATIOS:
                r = dict(dataset=key, seed=seed, ratio=cr, scope=scope,
                         n=int(mask.sum()))
                for name, yh in cand.items():
                    r[name] = cost(yv, yh, cr)

                # constant shrinkage, oracle over the grid on this very sample
                costs_c = [cost(yv, (base + c * pdelta)[mask], cr)
                           for c in SHRINK_GRID]
                j = int(np.argmin(costs_c))
                r["shrinkage (oracle)"] = costs_c[j]
                r["shrink_c_oracle"] = float(SHRINK_GRID[j])
                r["_grid"] = costs_c          # kept for the LOSO pass

                # risk rule with the uncertainty ordering destroyed
                acc = []
                for _ in range(a.perms):
                    wp = w.copy()
                    wp[mask] = rng.permutation(w[mask])
                    acc.append(cost(yv, (base + (1 - wp) * pdelta)[mask], cr))
                r["shuffled sigma"] = float(np.mean(acc))
                r["shuffled sigma sd"] = float(np.std(acc))

                # cost-optimal predictive quantile
                q = cr / (cr + 1.0)
                z = float(stats.norm.ppf(q))
                r["conditional quantile"] = cost(
                    yv, (base + pdelta + z * sig * s)[mask], cr)
                r["quantile_q"] = q
                rows.append(r)

    per = pd.DataFrame(rows)

    # ---- leave-one-seed-out constant, from the stored grids ----------------
    loso = []
    for (ds, cr, sc), g in per.groupby(["dataset", "ratio", "scope"]):
        grids = {int(r.seed): np.asarray(r._grid) for _, r in g.iterrows()}
        for sd in grids:
            others = [grids[o] for o in grids if o != sd]
            j = int(np.argmin(np.mean(others, axis=0))) if others else \
                int(np.argmin(grids[sd]))
            loso.append(dict(dataset=ds, ratio=cr, scope=sc, seed=sd,
                             **{"shrinkage (LOSO)": float(grids[sd][j]),
                                "shrink_c_loso": float(SHRINK_GRID[j])}))
    per = per.drop(columns=["_grid"]).merge(
        pd.DataFrame(loso), on=["dataset", "ratio", "scope", "seed"], how="left")

    METHODS = ["S5 plain", "S6 risk-conditioned", "persistence",
               "shrinkage (oracle)", "shrinkage (LOSO)", "shuffled sigma",
               "conditional quantile"]
    long = per.melt(id_vars=["dataset", "seed", "ratio", "scope", "n"],
                    value_vars=METHODS, var_name="method", value_name="cost")
    long.to_csv(os.path.join(a.out, "cost_controls_perseed.csv"), index=False)

    # ---- summary: paired % change against S5 plain -------------------------
    base5 = per.set_index(["dataset", "seed", "ratio", "scope"])["S5 plain"]
    recs = []
    for m in METHODS:
        v = per.set_index(["dataset", "seed", "ratio", "scope"])[m]
        rel = 100 * (v - base5) / base5
        t = rel.rename("rel").reset_index()
        t["method"] = m
        recs.append(t)
    rel = pd.concat(recs, ignore_index=True)
    summ = (rel.groupby(["scope", "ratio", "method"])
               .rel.agg(["mean", "std", "count"]).reset_index())
    summ.to_csv(os.path.join(a.out, "cost_controls_summary.csv"), index=False)

    for scope in ("global", "shock"):
        print("\n" + "=" * 92)
        print(f"{scope.upper()}  cost change vs S5 plain, % "
              f"(negative = cheaper; mean over 4 networks x 10 seeds)")
        print("=" * 92)
        p = summ[summ.scope == scope].pivot_table(index="method",
                                                  columns="ratio", values="mean")
        print(p.reindex(METHODS).to_string(float_format=lambda v: f"{v:+.2f}"))

    # ---- is S6 actually better than each control? --------------------------
    tests = []
    s6 = per.set_index(["dataset", "seed", "ratio", "scope"])["S6 risk-conditioned"]
    for m in METHODS:
        if m == "S6 risk-conditioned":
            continue
        v = per.set_index(["dataset", "seed", "ratio", "scope"])[m]
        for (sc, cr), idx in per.groupby(["scope", "ratio"]).groups.items():
            k = per.loc[idx].set_index(["dataset", "seed", "ratio", "scope"]).index
            x, b = s6.loc[k].to_numpy(), v.loc[k].to_numpy()
            d = x - b                      # negative = S6 cheaper
            t = stats.ttest_rel(x, b)
            tests.append(dict(scope=sc, ratio=cr, control=m, n=len(d),
                              s6_minus_control_pct=100 * np.mean(d / b),
                              s6_cheaper_in=int((d < 0).sum()),
                              p=float(t.pvalue)))
    te = pd.DataFrame(tests)
    te.to_csv(os.path.join(a.out, "cost_controls_tests.csv"), index=False)

    print("\n" + "=" * 92)
    print("S6 against each control: (S6 - control)/control in %, paired over "
          "40 dataset-seed cells")
    print("negative = S6 cheaper.  p from a paired t-test.")
    print("=" * 92)
    for scope in ("global", "shock"):
        print(f"\n-- {scope} --")
        q = te[te.scope == scope]
        print(q.pivot_table(index="control", columns="ratio",
                            values="s6_minus_control_pct")
               .to_string(float_format=lambda v: f"{v:+.2f}"))
        bad = q[(q.s6_minus_control_pct > 0) & (q.p < 0.05)]
        if len(bad):
            print(f"  controls S6 is significantly WORSE than:")
            print(bad[["control", "ratio", "s6_minus_control_pct", "p"]]
                  .to_string(index=False, float_format=lambda v: f"{v:.3g}"))
        good = q[(q.s6_minus_control_pct < 0) & (q.p < 0.05)]
        print(f"  significantly better than {len(good)}/{len(q)} control-ratio "
              f"cells, worse than {len(bad)}")

    print("\nchosen shrinkage constants (mean over seeds):")
    print(per.groupby(["scope", "ratio"])[["shrink_c_oracle", "shrink_c_loso"]]
             .mean().to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\nwrote {a.out}/cost_controls_perseed.csv, _summary.csv, _tests.csv")


if __name__ == "__main__":
    main()
