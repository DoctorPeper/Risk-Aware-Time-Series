"""Study 8 -- what the learnable shock weight alpha actually does during training.

Both reviewers question the adaptive shock weight of Eq. (6).  Their argument is
analytic and, read against the implementation, correct in its premises:

  S3/S4   L = mean[(1 + alpha * s_t) * (mu_t - y_t)^2]
          The base loss is a squared error, so it is nonnegative.  Therefore
          dL/d(alpha) = mean(s_t * (mu_t - y_t)^2) >= 0 at every step, and a
          gradient step on the raw parameter a can only move it downward.  With
          alpha = softplus(a) and a_0 = 0 the weight starts at ln 2 ~ 0.693 and
          decays monotonically -- the shock emphasis the stage is supposed to
          add is removed by the same optimizer that is supposed to learn it.

  S5      L = mean[(1 + alpha * s_t) * NLL_t],
          NLL_t = 0.5 * ((y_t - mu_t)^2 / sigma_t^2 + log sigma_t^2).
          A Gaussian NLL is a density, not an error: with log-variance clamped
          at -10 a single term can be as low as -5.  Whenever the mean NLL over
          shock observations is negative, dL/d(alpha) < 0 and the same update
          pushes alpha *up*, with softplus unbounded above.  Clamping the
          log-variance bounds NLL_t but not alpha.

Neither claim can be settled by reading the code alone, because the magnitude
depends on how many optimizer steps a run takes and on where early stopping
lands.  Nothing in the released artifacts answers it: alpha was never logged.
This script supplies the missing measurement.  It does not re-implement the
training loop -- it calls the same ``_fit_shock_variant`` the ladder calls, with
the logging hook enabled, so what it reports is what the reported runs did.

Outputs (--out results/ext_full/alpha):
  alpha_trace.csv    one row per (dataset, stage, a_init, seed, epoch)
  alpha_summary.csv  one row per run: alpha at init / best / final, extremes,
                     the sign of the mean shock-sample base loss, step count
  alpha_init.csv     the same summary restricted to the initialisation sweep

Reading the result:
  * alpha_best  is the value restored by early stopping and carried by the
    scored model.  alpha_final is where training left it.  The gap between them
    is the part no table in the paper reports.
  * shock_base_mean < 0 on S5 is the condition for upward drift.  Its sign is
    printed per epoch so the direction of travel is attributable, not inferred.

Usage
  python run_alpha_diagnostics.py --device cuda --seeds 5
  python run_alpha_diagnostics.py --device cuda --seeds 5 --init-sweep
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.datasets import DEFAULT_SUITE, expand, resolve          # noqa: E402
from src.pipeline import (LADDER_EPOCHS, PATIENCE, _fit_shock_variant,  # noqa: E402
                          prep)
from src.train_utils import loader, set_seed                     # noqa: E402

# The three stages that carry alpha.  S6 reuses the S5 fit, so it adds nothing.
STAGES = {
    "S3": dict(heteroscedastic=False, with_head=False),
    "S4": dict(heteroscedastic=False, with_head=True),
    "S5": dict(heteroscedastic=True, with_head=True),
}


def one_run(spec, stage, seed, device, tau, lam_bce, a_init):
    """Reproduce one ladder fit with alpha logging on."""
    set_seed(seed)
    c = prep(spec, None, None, tau, spec.main_window, use_delta=True, horizon=1)
    s_tr = c["s_tr"]
    dl = loader(c["Xtr"], c["ytr"], s=s_tr, bs=64)
    pos_w = torch.tensor([(len(s_tr) - s_tr.sum()) / max(s_tr.sum(), 1)],
                         dtype=torch.float32, device=device)

    log = []
    _fit_shock_variant(c, dl, pos_w, device, seed, LADDER_EPOCHS, lam_bce,
                       patience=PATIENCE, alpha_log=log, a_init=a_init,
                       **STAGES[stage])

    tr = pd.DataFrame(log)
    tr.insert(0, "a_init", a_init)
    tr.insert(0, "seed", seed)
    tr.insert(0, "stage", stage)
    tr.insert(0, "dataset", spec.key)
    tr["n_shock_train"] = int(s_tr.sum())
    tr["n_train"] = int(len(s_tr))
    return tr


def summarise(tr):
    """One row per run, from its own trace."""
    ep = tr[tr.epoch > 0]
    rest = tr[tr.epoch == -1]
    ai = float(tr.a_init.iloc[0])
    a0 = float(np.log1p(np.exp(-abs(ai))) + max(ai, 0.0))      # softplus(a_init)
    base = ep.shock_base_mean.dropna()
    return dict(
        dataset=tr.dataset.iloc[0], stage=tr.stage.iloc[0],
        a_init=ai, seed=int(tr.seed.iloc[0]),
        alpha_init=a0,
        alpha_best=float(rest.alpha.iloc[0]) if len(rest) else float("nan"),
        alpha_final=float(ep.alpha.iloc[-1]) if len(ep) else float("nan"),
        alpha_min=float(ep.alpha.min()) if len(ep) else float("nan"),
        alpha_max=float(ep.alpha.max()) if len(ep) else float("nan"),
        epochs_run=int(ep.epoch.max()) if len(ep) else 0,
        best_epoch=(int(ep.loc[ep.monitor.idxmin(), "epoch"]) if len(ep) else 0),
        steps=int(ep.steps.max()) if len(ep) else 0,
        grad_a_mean_first=float(ep.grad_a_mean.iloc[0]) if len(ep) else float("nan"),
        grad_a_mean_last=float(ep.grad_a_mean.iloc[-1]) if len(ep) else float("nan"),
        shock_base_mean_first=float(base.iloc[0]) if len(base) else float("nan"),
        shock_base_mean_last=float(base.iloc[-1]) if len(base) else float("nan"),
        shock_base_negative_epochs=int((base < 0).sum()),
        n_shock_train=int(tr.n_shock_train.iloc[0]),
        n_train=int(tr.n_train.iloc[0]),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="default",
                    help="'default' | 'all' | comma-separated keys")
    ap.add_argument("--stages", default="S3,S4,S5")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--lam-bce", type=float, default=0.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/ext_full/alpha")
    ap.add_argument("--init-sweep", action="store_true",
                    help="also sweep a_init in {-2, 0, +2} at seed 0")
    ap.add_argument("--init-values", default="-2.0,0.0,2.0")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    keys = expand(a.datasets)
    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    for s in stages:
        if s not in STAGES:
            raise SystemExit(f"unknown stage '{s}'; known: {sorted(STAGES)}")

    jobs = [(k, s, seed, 0.0) for k in keys for s in stages
            for seed in range(a.seeds)]
    if a.init_sweep:
        inits = [float(v) for v in a.init_values.split(",")]
        jobs += [(k, s, 0, v) for k in keys for s in stages
                 for v in inits if v != 0.0]

    traces, rows = [], []
    for i, (key, stage, seed, a_init) in enumerate(jobs, 1):
        spec = resolve(key)
        print(f"[{i:3d}/{len(jobs)}] {spec.key:16s} {stage}  seed={seed} "
              f"a_init={a_init:+.1f}", flush=True)
        tr = one_run(spec, stage, seed, a.device, a.tau, a.lam_bce, a_init)
        traces.append(tr)
        r = summarise(tr)
        rows.append(r)
        print(f"          alpha: init {r['alpha_init']:.4f} -> best "
              f"{r['alpha_best']:.4g} -> final {r['alpha_final']:.4g}   "
              f"(range {r['alpha_min']:.4g}..{r['alpha_max']:.4g}, "
              f"{r['epochs_run']} ep / {r['steps']} steps, "
              f"shock base {r['shock_base_mean_last']:+.4g})", flush=True)

    trace = pd.concat(traces, ignore_index=True)
    summ = pd.DataFrame(rows)
    trace.to_csv(os.path.join(a.out, "alpha_trace.csv"), index=False)
    summ[summ.a_init == 0.0].to_csv(
        os.path.join(a.out, "alpha_summary.csv"), index=False)
    if a.init_sweep:
        summ.to_csv(os.path.join(a.out, "alpha_init.csv"), index=False)

    print("\n" + "=" * 78)
    print("alpha at the restored (scored) checkpoint -- mean over seeds")
    print("=" * 78)
    main_grid = summ[summ.a_init == 0.0]
    piv = main_grid.pivot_table(index="dataset", columns="stage",
                                values="alpha_best", aggfunc="mean")
    print(piv.to_string(float_format=lambda v: f"{v:.4g}"))
    print("\nalpha at the end of training -- mean over seeds")
    print(main_grid.pivot_table(index="dataset", columns="stage",
                                values="alpha_final", aggfunc="mean")
          .to_string(float_format=lambda v: f"{v:.4g}"))
    print("\nepochs in which the mean shock-sample base loss was negative "
          "(upward drift condition)")
    print(main_grid.pivot_table(index="dataset", columns="stage",
                                values="shock_base_negative_epochs",
                                aggfunc="mean").to_string())
    print(f"\nwrote {a.out}/alpha_trace.csv, alpha_summary.csv"
          + (", alpha_init.csv" if a.init_sweep else ""))


if __name__ == "__main__":
    main()
