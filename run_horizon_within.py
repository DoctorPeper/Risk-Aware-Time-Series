"""Study 12 -- score the horizon ladder on the within-horizon shock population.

The shock label attached to an H-step target is the label of the FINAL one-step
change into that target, because a shock is defined as a property of the
traffic rather than of the forecasting task. That keeps the shock population
identical across horizons, which is what makes the horizons comparable, but it
means a long-horizon "shock subset" contains targets preceded by a large single
step, not targets whose forecast window contained a large movement. The overlap
with the H-step-change definition falls to between 0.015 and 0.283 at H = 24.

Reviewer 1's eleventh point asks for the other population: targets whose
forecast horizon contains a shock anywhere, not only at its last step. This
runner scores both, from one set of fits, so the two readings sit side by side
rather than one replacing the other.

The two populations, for a forecast issued at time t for time t + H:

  endpoint        z_{t+H} = 1, i.e. the one-step change x_{t+H} - x_{t+H-1} is
                  extreme. The released definition. Rare at every horizon.
  within-horizon  any of z_{t+1}, ..., z_{t+H} is 1, i.e. some one-step change
                  inside the forecast window is extreme. Contains the endpoint
                  population by construction, and at H = 24 covers 17.7% to
                  61.0% of all targets -- no longer a rare-event subset, which
                  is itself the finding worth reporting.

Index alignment is the one thing that can silently go wrong here, so it is
checked rather than trusted. Target j spans x[tgt_j] (the reconstruction base)
to x[tgt_j + H], its in-horizon one-step changes are dx1[tgt_j : tgt_j + H],
and its endpoint change is dx1[tgt_j + H - 1]. The runner asserts that
z1[tgt + H - 1] reproduces the shock mask the pipeline returned, for every run.
If that assertion ever fails, no number below means anything.

A note on what the within-horizon numbers can support. Scoring a forecast of
x_{t+H} on "something happened in between" does not make it a forecast of that
event: a model is credited for the endpoint value regardless of the path taken
to it. The population answers "how does the model do when the window was
turbulent", not "does the model predict shocks at horizon H". The manuscript
should say the former.

Outputs (--out results/ext_full/horizon_within):
  within_perseed.csv   one row per (dataset, horizon, seed, stage) with the
                       metric block on both populations and both counts
  within_summary.csv   seed means, plus the coverage of each population
  alignment_check.csv  the endpoint-reproduction assertion, per run

Usage
  python run_horizon_within.py --device cuda --seeds 1 --horizons 1,6
  python run_horizon_within.py --device cuda --seeds 5
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import src.metrics as M
from src.data_utils import make_delta, shock_labels
from src.datasets import expand, load_series, resolve
from src.pipeline import stage_ladder, train_fit_idx

# Metrics kept from each scoring pass. "Shock " is the prefix evaluate() gives
# whichever mask it is handed, so the same block is read twice under two names.
KEEP = ("MAE", "RMSE", "MASE-1", "sMAPE",
        "Shock MAE", "Shock RMSE", "Shock MASE-1", "Shock sMAPE", "Shock n")


def one_step_labels(key, tau, ratio=0.8):
    """The one-step shock labels of the whole series, exactly as prep builds
    them: two-sided, with mu and sigma estimated on the fitting portion only."""
    spec = resolve(key)
    x, _, _ = load_series(spec, None, None, return_mask=True)
    dx1, _ = make_delta(x)
    s1, _, _ = shock_labels(dx1, tau=tau, two_sided=True,
                            fit_idx=train_fit_idx(len(dx1), ratio))
    return np.asarray(s1).astype(bool)


def within_mask(s1, tgt, H):
    """True where any one-step change inside the forecast horizon is extreme.

    dx1[i] is x[i+1] - x[i], so the changes inside the window of target j are
    dx1[tgt_j : tgt_j + H]. A prefix sum answers every target in one pass,
    which matters because tgt can hold thousands of entries.
    """
    cum = np.concatenate([[0], np.cumsum(s1.astype(np.int64))])
    lo = np.clip(tgt, 0, len(s1))
    hi = np.clip(tgt + H, 0, len(s1))
    return (cum[hi] - cum[lo]) > 0


def score_pass(preds, stage, mask, denom1, denom_s):
    y = preds["y_true_level"]
    p = preds[f"{stage.lower()}_level"]
    return M.evaluate(y, p, mask, valid=preds["valid"],
                      denom1=float(denom1), denom_s=float(denom_s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="default")
    ap.add_argument("--horizons", default="1,6,24")
    ap.add_argument("--stages", default="S1,S2,S3,S4,S5,S6")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/ext_full/horizon_within")
    ap.add_argument("--dump-preds", action="store_true",
                    help="also write preds_*.npz, so the populations can be "
                         "re-scored without retraining")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    keys = expand(a.datasets)
    horizons = [int(v) for v in a.horizons.split(",")]
    stages = tuple(s.strip() for s in a.stages.split(",") if s.strip())

    rows, checks = [], []
    for key in keys:
        s1 = one_step_labels(key, a.tau)
        for H in horizons:
            for sd in range(a.seeds):
                print(f"[{key}] H={H} seed {sd}", flush=True)
                df, preds = stage_ladder(key, tau=a.tau, device=a.device,
                                         seed=sd, stages=stages, horizon=H)
                tgt = np.asarray(preds["tgt"])
                endpoint = np.asarray(preds["shock"]).astype(bool)

                # --- alignment assertion -------------------------------------
                # z1[tgt + H - 1] must reproduce the pipeline's own endpoint
                # mask. This is the only check that the index carried through
                # the dump means what this runner thinks it means.
                recon = s1[np.clip(tgt + H - 1, 0, len(s1) - 1)]
                ok = bool(np.array_equal(recon, endpoint))
                checks.append(dict(dataset=key, horizon=H, seed=sd,
                                   endpoint_reproduced=ok,
                                   n_mismatch=int((recon != endpoint).sum()),
                                   n_targets=int(len(tgt))))
                if not ok:
                    raise SystemExit(
                        f"index alignment failed on {key} H={H} seed {sd}: "
                        f"{int((recon != endpoint).sum())} of {len(tgt)} "
                        f"endpoint labels not reproduced. Refusing to score.")

                wit = within_mask(s1, tgt, H)
                valid = np.asarray(preds["valid"], bool)
                if a.dump_preds:
                    d = os.path.join(a.out, "dumps", key)
                    os.makedirs(d, exist_ok=True)
                    np.savez(os.path.join(d, f"preds_H{H}_seed{sd}.npz"),
                             within=wit, **preds)

                for stage in df.Stage:
                    ep = score_pass(preds, stage, endpoint,
                                    preds["denom1"], preds["denom_s"])
                    wi = score_pass(preds, stage, wit,
                                    preds["denom1"], preds["denom_s"])
                    rec = dict(dataset=key, horizon=H, seed=sd, Stage=stage,
                               n_targets=int(valid.sum()),
                               n_endpoint=int((valid & endpoint).sum()),
                               n_within=int((valid & wit).sum()),
                               within_coverage=float((valid & wit).sum()
                                                     / max(valid.sum(), 1)))
                    for k in KEEP:
                        if k in ep:
                            rec[f"endpoint {k}"] = ep[k]
                        if k in wi:
                            rec[f"within {k}"] = wi[k]
                    rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "within_perseed.csv"), index=False)
    chk = pd.DataFrame(checks)
    chk.to_csv(os.path.join(a.out, "alignment_check.csv"), index=False)

    g = (df.groupby(["dataset", "horizon", "Stage"])
           .mean(numeric_only=True).reset_index())
    g.to_csv(os.path.join(a.out, "within_summary.csv"), index=False)

    print(f"\n== index alignment: {int(chk.endpoint_reproduced.sum())}"
          f"/{len(chk)} runs reproduced the endpoint mask ==")

    print("\n== population sizes ==")
    pop = (df[df.Stage == df.Stage.iloc[0]]
           .groupby(["dataset", "horizon"])
           [["n_targets", "n_endpoint", "n_within", "within_coverage"]].mean())
    print(pop.round(3).to_string())

    print("\n== shock MASE-1: endpoint vs within-horizon ==")
    cols = ["endpoint Shock MASE-1", "within Shock MASE-1"]
    have = [c for c in cols if c in g.columns]
    if have:
        print(g.groupby(["dataset", "horizon", "Stage"])[have]
               .mean().round(4).to_string())

    print(f"\nwrote {a.out}/within_perseed.csv, within_summary.csv, "
          f"alignment_check.csv")


if __name__ == "__main__":
    main()
