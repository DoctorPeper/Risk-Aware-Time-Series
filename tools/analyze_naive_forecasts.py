"""Actual test-period naive forecasts, evaluated as forecasts
(reviewer 1, point 10; also the Fig. 2 caption issue in point 3).

`src.metrics.naive_denominator` is the IN-SAMPLE MAE of the naive forecast on
the development-period level series.  MASE-1 therefore divides a test-period
model error by a development-period naive error.  That is a scaling reference,
not a comparison against a forecaster, and the paper never evaluates persistence
or a seasonal naive ON the test period as competing forecasts.  The reviewer is
right to ask, and the Fig. 2 caption needs the same distinction.

Both baselines are properties of the series, so no model is trained here.  For a
target at series index t+H:

    persistence (H-step naive)   yhat = x[t]
    seasonal naive              yhat = x[t+H-s],  s = spec.season
                                (7 on daily kospo, 24 on the hourly networks)

They are scored with `src.metrics.evaluate` on exactly the evaluable test subset
the models are scored on -- the same windowing, the same chronological split and
the same contamination mask -- and against the same MASE denominators, so the
numbers sit in the released tables without adjustment.

Outputs (--out results/ext_full/naive_forecasts):
  naive_forecasts.csv     per network: both baselines and every ladder stage
  naive_vs_models.csv     model-vs-baseline differences, paired by seed

Usage
  python tools/analyze_naive_forecasts.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import metrics as M                                       # noqa: E402
from src.data_utils import chrono_split, make_delta, shock_labels, windowize_h  # noqa: E402
from src.datasets import expand, resolve, load_series              # noqa: E402


def build(key, tau=2.0, H=1, ratio=0.8):
    """The evaluable test subset and the two naive forecasts on it."""
    spec = resolve(key)
    x, dates, art = load_series(spec, None, None, return_mask=True)
    W, s = spec.main_window, int(spec.season)

    def train_fit_idx(n, r=ratio):       # inlined from src.pipeline (torch-free here)
        return np.arange(int(n * r))

    dx1, _ = make_delta(x)
    s1, _, _ = shock_labels(dx1, tau=tau, two_sided=True,
                            fit_idx=train_fit_idx(len(dx1)))
    shock_at = s1[H - 1:]
    dH = x[H:] - x[:-H]
    art_dH = art[H:] | art[:-H]
    true_level_arr = x[H:]
    x_base = x[:-H]

    Xw, yw, idx = windowize_h(dH, W, H)
    tgt = idx + H
    artw, art_tgt, _ = windowize_h(art_dH.astype(np.float32), W, H)
    valid_w = ~(artw.astype(bool).any(axis=1) | art_tgt.astype(bool))
    tr, te = chrono_split(len(Xw), ratio)

    true_level = true_level_arr[tgt]
    base_w = x_base[tgt]                       # == x[tgt] : the H-step naive
    # seasonal naive: the observation one season before the target
    si = tgt + H - s
    seas = np.where(si >= 0, x[np.clip(si, 0, len(x) - 1)], np.nan)

    lvl_tr = true_level[tr]
    denom1 = M.naive_denominator(lvl_tr, H)
    denom_s = M.naive_denominator(lvl_tr, s)
    syw = shock_at[tgt].astype(np.int64)

    ok = valid_w[te] & np.isfinite(seas[te])
    return dict(spec=spec, season=s, te=te,
                y=true_level[te], persistence=base_w[te], seasonal=seas[te],
                shock=syw[te], valid=valid_w[te], valid_seas=ok,
                denom1=denom1, denom_s=denom_s,
                n_seasonal_dropped=int((valid_w[te] & ~np.isfinite(seas[te])).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="default")
    ap.add_argument("--ladder",
                    default="results/ext_full/crossdataset/raw_ladder_perseed.csv")
    ap.add_argument("--out", default="results/ext_full/naive_forecasts")
    ap.add_argument("--tau", type=float, default=2.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rows = []
    for key in expand(a.datasets):
        c = build(key, tau=a.tau)
        for name, pred, valid in (("persistence (test period)", c["persistence"],
                                   c["valid"]),
                                  ("seasonal naive (test period)", c["seasonal"],
                                   c["valid_seas"])):
            r = dict(dataset=key, label=c["spec"].label, season=c["season"],
                     Stage=name, seed=np.nan,
                     n_seasonal_dropped=c["n_seasonal_dropped"])
            r.update(M.evaluate(c["y"], pred, c["shock"], valid=valid,
                                denom1=c["denom1"], denom_s=c["denom_s"]))
            rows.append(r)
        print(f"{c['spec'].label:32s} season {c['season']:3d}  "
              f"test targets {int(c['valid'].sum()):5d}  "
              f"seasonal dropped {c['n_seasonal_dropped']}")
    nai = pd.DataFrame(rows)

    lad = pd.read_csv(a.ladder)
    lad = lad[(lad.horizon == 1) & (lad.tau == a.tau)]
    keep = ["dataset", "Stage", "seed", "MAE", "MASE-1", "Shock MAE",
            "Shock MASE-1"]
    both = pd.concat([nai[[c for c in keep if c in nai.columns]],
                      lad[keep]], ignore_index=True)
    both.to_csv(os.path.join(a.out, "naive_forecasts.csv"), index=False)

    for m in ("MASE-1", "Shock MASE-1"):
        print("\n" + "=" * 96)
        print(f"{m}: test-period naive forecasts beside the ladder "
              f"(models are seed means)")
        print("=" * 96)
        t = both.pivot_table(index="dataset", columns="Stage", values=m,
                             aggfunc="mean")
        order = [c for c in ["persistence (test period)",
                             "seasonal naive (test period)",
                             "S1", "S2", "S3", "S4", "S5", "S6"] if c in t.columns]
        print(t[order].to_string(float_format=lambda v: f"{v:.4f}"))

    # paired: does each stage beat each baseline, per seed?
    recs = []
    for (ds), g in lad.groupby("dataset"):
        for base in ("persistence (test period)", "seasonal naive (test period)"):
            b = nai[(nai.dataset == ds) & (nai.Stage == base)]
            if b.empty:
                continue
            for st, h in g.groupby("Stage"):
                for m in ("MASE-1", "Shock MASE-1"):
                    v = h[m].dropna().to_numpy()
                    bv = float(b[m].iloc[0])
                    if len(v) < 2 or not np.isfinite(bv):
                        continue
                    rel = 100 * (v - bv) / bv
                    t = stats.ttest_1samp(v, bv)
                    recs.append(dict(dataset=ds, Stage=st, baseline=base,
                                     metric=m, n=len(v), model=float(v.mean()),
                                     baseline_value=bv, rel_pct=float(rel.mean()),
                                     p=float(t.pvalue)))
    cmp = pd.DataFrame(recs)
    cmp.to_csv(os.path.join(a.out, "naive_vs_models.csv"), index=False)

    for base in ("persistence (test period)", "seasonal naive (test period)"):
        print("\n" + "=" * 96)
        print(f"MODEL vs {base}: % change (negative = the model is better)")
        print("=" * 96)
        for m in ("MASE-1", "Shock MASE-1"):
            q = cmp[(cmp.baseline == base) & (cmp.metric == m)]
            if q.empty:
                continue
            print(f"\n-- {m} --")
            print(q.pivot_table(index="dataset", columns="Stage",
                                values="rel_pct")
                   .to_string(float_format=lambda v: f"{v:+.2f}"))
            worse = q[(q.rel_pct > 0) & (q.p < 0.05)]
            print(f"  stages significantly WORSE than this baseline: "
                  f"{len(worse)}/{len(q)}")
            if len(worse):
                print(worse[["dataset", "Stage", "rel_pct", "p"]]
                      .to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    print(f"\nwrote {a.out}/naive_forecasts.csv, naive_vs_models.csv")


if __name__ == "__main__":
    main()
