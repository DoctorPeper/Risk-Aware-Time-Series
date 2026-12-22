"""Multi-horizon alignment, physical time and evaluable shock counts
(reviewer 1, point 11).

Three things the reviewer asks for, none of them currently stated.

1. PHYSICAL TIME.  H is reported as a bare step count, so H = 24 means one day
   on the three hourly networks and twenty-four days on kospo_daily.  The table
   below gives the physical span per network so the horizons are not read as
   comparable.

2. LABEL ALIGNMENT.  Read off src/pipeline.py:prep:

       dx1  = x[1:] - x[:-1]                      one-step change
       s1   = shock_labels(dx1, tau, fit_idx=...) s1[i] labels the change
                                                  arriving at time i+1
       shock_at = s1[H-1:]                        shock_at[j] = s1[j+H-1]
       tgt  = idx + H
       syw  = shock_at[tgt]      = s1[tgt+H-1]
       target level = x[tgt+H]

   So the label attached to an H-step target at time tgt+H is the label of the
   FINAL ONE-STEP CHANGE INTO that timestamp -- not a property of the H-step
   change the model actually predicts.  The shock definition is deliberately
   held fixed across horizons, which is defensible, but it has a consequence
   worth stating: at H = 24 the model predicts y_{t+24} - y_t while the shock
   subset is selected by whether the last single step before the target was
   large, which a 24-step-ahead forecast cannot be expected to anticipate.

   This script quantifies what that choice costs by comparing it against the
   definition a reader might assume -- that the H-STEP change itself exceeds
   tau standard deviations of the H-step change distribution -- and reporting
   the overlap between the two subsets.  Neither is recomputed from a model:
   both are properties of the series.

3. EVALUABLE SHOCK COUNTS per horizon and per threshold, in the test period,
   after the contamination mask.  A shock-only metric computed on a handful of
   targets is not a measurement, and the counts are what let a reader see that.

Outputs (--out results/ext_full/horizon_alignment):
  horizon_physical_time.csv
  horizon_label_overlap.csv
  horizon_shock_counts.csv

Usage
  python tools/analyze_horizon_alignment.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

HORIZONS = (1, 6, 24)
TAUS = (1.5, 2.0, 2.5, 3.0)
# Hours per step, by dataset resolution.
STEP_HOURS = {"kospo_daily": 24.0, "abilene_daily": 24.0, "geant_daily": 24.0,
              "cesnet_daily": 24.0, "abilene_hourly": 1.0, "geant_hourly": 1.0,
              "cesnet_hourly": 1.0}


def human(hours):
    if hours < 24:
        return f"{hours:g} h"
    d = hours / 24.0
    return f"{d:g} d" if d < 14 else f"{d / 7:g} wk"


def build(key, H, tau, ratio=0.8):
    """Rebuild the evaluation subset for one (dataset, H, tau), torch-free."""
    from src.data_utils import (chrono_split, make_delta, shock_labels,
                                windowize_h)
    from src.datasets import load_series, resolve

    # Inlined from src.pipeline.train_fit_idx, which cannot be imported here
    # because src.pipeline pulls in torch and this analysis needs none.  Keep
    # the two in step: it is one line in both places.
    def train_fit_idx(n, r=ratio):
        return np.arange(int(n * r))

    spec = resolve(key)
    x, dates, art = load_series(spec, None, None, return_mask=True)
    W = spec.main_window
    N = len(x)

    dx1, _ = make_delta(x)
    s1, mu_d, sd_d = shock_labels(dx1, tau=tau, two_sided=True,
                                  fit_idx=train_fit_idx(len(dx1), ratio))
    shock_at = s1[H - 1:]

    dH = x[H:] - x[:-H]
    art_dH = art[H:] | art[:-H]
    Xw, yw, idx = windowize_h(dH, W, H)
    tgt = idx + H

    # as implemented: the last one-step change into the target timestamp
    sy_impl = shock_at[tgt].astype(bool)

    # the alternative a reader might assume: the H-step change itself is extreme
    fit_H = train_fit_idx(len(dH), ratio)
    sH, _, _ = shock_labels(dH, tau=tau, two_sided=True, fit_idx=fit_H)
    sy_hstep = sH[tgt].astype(bool)

    # reviewer 1, point 11: endpoint shock vs a shock ANYWHERE in the horizon.
    # The implemented label fires only if the final one-step change into the
    # target is extreme; a forecast made H steps earlier may instead be asked
    # to anticipate a shock occurring at any point of the intervening window.
    # s1[j] labels the change arriving at time j+1, so the changes arriving in
    # (t, t+H] for a target at t+H are s1[t .. t+H-1].
    cum = np.concatenate([[0], np.cumsum(s1.astype(np.int64))])
    lo = np.clip(tgt, 0, len(s1))
    hi = np.clip(tgt + H, 0, len(s1))
    sy_within = (cum[hi] - cum[lo]) > 0

    artw, art_tgt, _ = windowize_h(art_dH.astype(np.float32), W, H)
    valid = ~(artw.astype(bool).any(axis=1) | art_tgt.astype(bool))
    _, te = chrono_split(len(Xw), ratio)
    te_mask = np.zeros(len(Xw), bool)
    te_mask[te] = True
    ev = te_mask & valid                       # evaluable test targets

    return dict(
        dataset=key, H=H, tau=tau, W=int(W), N_series=int(N),
        n_windows=int(len(Xw)), n_test=int(te_mask.sum()),
        n_evaluable=int(ev.sum()),
        n_excluded_contaminated=int((te_mask & ~valid).sum()),
        shock_N_implemented=int((ev & sy_impl).sum()),
        shock_N_hstep_definition=int((ev & sy_hstep).sum()),
        shock_N_within_horizon=int((ev & sy_within).sum()),
        within_and_endpoint=int((ev & sy_within & sy_impl).sum()),
        within_not_endpoint=int((ev & sy_within & ~sy_impl).sum()),
        both=int((ev & sy_impl & sy_hstep).sum()),
        impl_only=int((ev & sy_impl & ~sy_hstep).sum()),
        hstep_only=int((ev & ~sy_impl & sy_hstep).sum()),
        step_hours=STEP_HOURS.get(key, np.nan),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="default")
    ap.add_argument("--out", default="results/ext_full/horizon_alignment")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from src.datasets import expand
    keys = expand(a.datasets)

    recs = [build(k, H, tau) for k in keys for H in HORIZONS for tau in TAUS]
    d = pd.DataFrame(recs)

    # ---- 1. physical time -------------------------------------------------
    phys = (d[d.tau == 2.0][["dataset", "step_hours", "H", "W"]]
            .drop_duplicates().copy())
    phys["horizon span"] = [human(r.step_hours * r.H) for r in phys.itertuples()]
    phys["window span"] = [human(r.step_hours * r.W) for r in phys.itertuples()]
    phys.to_csv(os.path.join(a.out, "horizon_physical_time.csv"), index=False)
    print("=" * 92)
    print("1. PHYSICAL TIME  (H is a step count, not a duration)")
    print("=" * 92)
    print(phys.pivot_table(index="dataset", columns="H", values="horizon span",
                           aggfunc="first").to_string())
    print("\n  window W in physical time:")
    print(phys[["dataset", "W", "window span"]].drop_duplicates()
          .to_string(index=False))
    print("\n  H = 24 is one day on the hourly networks and twenty-four days on "
          "kospo_daily.\n  Reported as a bare step count these are not "
          "comparable horizons.")

    # ---- 2. label alignment ----------------------------------------------
    ov = d[d.tau == 2.0][["dataset", "H", "n_evaluable",
                          "shock_N_implemented", "shock_N_hstep_definition",
                          "both", "impl_only", "hstep_only"]].copy()
    ov["jaccard"] = ov.both / (ov.both + ov.impl_only + ov.hstep_only).replace(0, np.nan)
    ov.to_csv(os.path.join(a.out, "horizon_label_overlap.csv"), index=False)
    print("\n" + "=" * 92)
    print("2. LABEL ALIGNMENT at tau = 2.0  (implemented = last one-step change "
          "into the target)")
    print("=" * 92)
    print(ov.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n  'jaccard' is the overlap between the implemented subset and the "
          "H-step-change\n  definition.  At H = 1 the two coincide by "
          "construction; the gap at H = 6 and 24\n  is the size of the "
          "modelling choice the manuscript does not currently state.")

    # ---- 3. evaluable shock counts ---------------------------------------
    d.to_csv(os.path.join(a.out, "horizon_shock_counts.csv"), index=False)
    print("\n" + "=" * 92)
    print("3. EVALUABLE SHOCK TARGETS in the test period, after the "
          "contamination mask")
    print("=" * 92)
    print(d.pivot_table(index=["dataset", "H"], columns="tau",
                        values="shock_N_implemented")
           .to_string(float_format=lambda v: f"{v:.0f}"))
    print("\n  evaluable test targets (denominator) and contaminated exclusions:")
    print(d[d.tau == 2.0][["dataset", "H", "n_test", "n_evaluable",
                           "n_excluded_contaminated"]]
          .to_string(index=False))
    print("\n" + "=" * 92)
    print("ENDPOINT vs WITHIN-HORIZON SHOCK POPULATIONS (reviewer 1, point 11)")
    print("=" * 92)
    wh = d[d.tau == 2.0][["dataset", "H", "n_evaluable",
                          "shock_N_implemented", "shock_N_within_horizon",
                          "within_and_endpoint", "within_not_endpoint"]].copy()
    wh["within_rate"] = wh.shock_N_within_horizon / wh.n_evaluable
    print(wh.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n  'endpoint' is the implemented label: the final one-step change "
          "into the target.\n  'within horizon' fires if ANY one-step change "
          "in the intervening H steps is\n  extreme. At H = 1 they coincide. "
          "At H = 24 the within-horizon population is\n  far larger and "
          "mostly disjoint from the endpoint one, so the two ask different\n"
          "  questions of a long-horizon forecast.")
    print("\n  Scoring a model on the within-horizon subset requires "
          "per-observation predictions\n  at H > 1, which the horizon study "
          "does not currently store; the counts below\n  bound what such a "
          "re-scoring would cover.")

    thin = d[d.shock_N_implemented < 10]
    print(f"\n  cells with fewer than 10 evaluable shock targets: "
          f"{len(thin)}/{len(d)}")
    if len(thin):
        print(thin[["dataset", "H", "tau", "shock_N_implemented"]]
              .to_string(index=False))
    print(f"\nwrote {a.out}/horizon_physical_time.csv, horizon_label_overlap.csv, "
          f"horizon_shock_counts.csv")


if __name__ == "__main__":
    main()
