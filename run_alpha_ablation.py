"""Study 9 -- does the shock weight alpha matter at all?

Study 8 established what alpha does: it starts at softplus(0) = ln 2 and decays
monotonically, because for a nonnegative base loss d(loss)/d(alpha) >= 0 holds
by construction (measured: 0 negative epochs out of 317).  Where it stops is set
almost entirely by how many optimizer steps the run happens to take
(Spearman(steps, alpha_final) = -0.99), not by the data.  So "adaptive" is the
wrong word for it.

That leaves the question the reviewers actually care about, which Study 8 cannot
answer: whether any of the reported S3-S6 results depend on alpha.  This study
answers it by fixing alpha at a grid of values and re-running the ladder.  With
``freeze_alpha=True`` the weight is a constant kept out of the optimizer; the
seed, the optimizer, the epoch budget, the stopping rule and the scoring are
untouched, so a sweep over the grid is an ablation of alpha and nothing else.

Two readings matter:
  * alpha = 0 removes the shock weighting entirely, and S3 then reproduces S2
    exactly -- every metric and the stopping epoch, on all four networks.  The
    shock-aware loader shuffles the same permutation as the plain one, because
    a TensorDataset's order does not depend on how many tensors it holds, and
    at alpha = 0 the weighted loss is literally the squared error S2 minimises.
    The sweep therefore varies alpha and nothing else: not the model, the
    optimizer, the epoch budget, the stopping rule or the batch order.  This is
    what makes S3 - S2 an isolated measurement of the objective rather than of
    the training pipeline, and ``--reference`` plus this identity are the two
    checks that have to hold before any ablation number is quoted.
  * a flat sweep means the shock weighting was never load-bearing, which
    answers reviewer 1 points 1 and 2 together: a mechanism that does nothing
    cannot be broken by collapsing or by diverging.  A sweep with structure
    means alpha matters and has to be selected honestly, on validation, rather
    than left to the step budget.

``--reference`` first reruns the released configuration (learned alpha,
a_init = 0) and diffs it against results/ext_full/crossdataset/
raw_ladder_perseed.csv, so the patch that added these knobs is shown to have
changed nothing before any ablation number is believed.

Outputs (--out results/ext_full/alpha_ablation):
  ladder_alpha_perseed.csv   scored ladder rows, one per (dataset, alpha, seed,
                             stage), with the same columns as the released
                             raw_ladder_perseed.csv plus a_init/alpha_mode
  ladder_alpha_summary.csv   seed means per (dataset, alpha, stage)
  reference_check.csv        --reference only: released vs rerun, per metric

Usage
  python run_alpha_ablation.py --device cuda --reference --seeds 1
  python run_alpha_ablation.py --device cuda --seeds 1
  python run_alpha_ablation.py --device cuda --seeds 5 --stages S2,S3,S4,S5,S6
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.datasets import expand, resolve                      # noqa: E402
from src.pipeline import LADDER_EPOCHS, stage_ladder           # noqa: E402

RELEASED = "results/ext_full/crossdataset/raw_ladder_perseed.csv"

# Metrics compared by --reference.  Reconstruction is deterministic given the
# fitted weights, so an unchanged training path must reproduce these exactly.
CHECK_COLS = ("MAE", "RMSE", "MASE-1", "MASE-s", "Shock MAE", "Shock MASE-1",
              "stop_epoch")


def a_for(alpha):
    """Raw parameter a with softplus(a) == alpha.

    alpha = 0 is unreachable exactly; a = -30 gives softplus(a) ~ 1e-13, which
    is zero to float32 and removes the weighting for every practical purpose.
    NaN is rejected rather than propagated: it would silently poison the first
    backward pass, leave every weight NaN, and surface only as unscorable
    predictions after a full training run.
    """
    if alpha != alpha:
        raise ValueError("alpha is NaN -- a fixed value is required here")
    if alpha <= 0:
        return -30.0
    if alpha > 30:                      # softplus is the identity up here
        return float(alpha)
    return float(math.log(math.expm1(alpha)))


def run_grid(keys, alphas, seeds, stages, tau, device, freeze,
             patience=None, dump_root=None):
    rows = []
    jobs = [(k, al, sd) for k in keys for al in alphas for sd in range(seeds)]
    for i, (key, al, sd) in enumerate(jobs, 1):
        spec = resolve(key)
        # The released configuration initialises the raw parameter at 0 and
        # learns it; only a frozen sweep derives a from a target alpha.
        a0 = a_for(al) if freeze else 0.0
        tag = f"alpha={al:.4g}" if freeze else "alpha=learned"
        print(f"[{i:3d}/{len(jobs)}] {spec.key:16s} {tag:16s} seed={sd}",
              flush=True)
        d, preds = stage_ladder(spec, tau=tau, device=device, seed=sd,
                                stages=stages, a_init=a0, freeze_alpha=freeze,
                                patience=patience)
        if dump_root is not None:
            # Same payload and layout as run_crossdataset.py writes, so the
            # existing calibration and cost tools read these without changes.
            sub_dir = os.path.join(dump_root, f"alpha_{al:g}" if freeze
                                   else "alpha_learned", spec.key)
            os.makedirs(sub_dir, exist_ok=True)
            np.savez(os.path.join(sub_dir, f"preds_seed{sd}.npz"), **preds)
        d = pd.DataFrame(d)
        d["alpha_target"] = al if freeze else float("nan")
        rows.append(d)
        # A scored stage must produce a number.  NaN here means the fit
        # diverged rather than that the metric is undefined, and it is worth
        # saying so at the point of failure instead of at the summary.
        if d["MASE-1"].isna().any():
            bad = d.loc[d["MASE-1"].isna(), "Stage"].tolist()
            print(f"          ** unscorable stages {bad}: the fit produced no "
                  f"finite predictions **", flush=True)
        for _, r in d.iterrows():
            print(f"          {r.Stage}  MASE-1 {r['MASE-1']:.4f}   "
                  f"Shock MASE-1 {r['Shock MASE-1']:.4f}   "
                  f"ep {r.get('stop_epoch', float('nan'))}", flush=True)
    return pd.concat(rows, ignore_index=True)


def reference_check(keys, seeds, stages, tau, device, out):
    """Rerun the released configuration and diff it against the release."""
    if not os.path.exists(RELEASED):
        raise SystemExit(f"{RELEASED} not found -- cannot check reproduction.")
    old = pd.read_csv(RELEASED)
    old = old[(old.horizon == 1) & (old.tau == tau)]
    new = run_grid(keys, [float("nan")], seeds, stages, tau, device, False)

    keyc = ["dataset", "seed", "Stage"]
    m = new.merge(old, on=keyc, suffixes=("_new", "_old"), how="inner")
    if m.empty:
        raise SystemExit("no overlapping (dataset, seed, Stage) rows to check.")
    recs = []
    for c in CHECK_COLS:
        a, b = m.get(f"{c}_new"), m.get(f"{c}_old")
        if a is None or b is None:
            continue
        d = (a.astype(float) - b.astype(float)).abs()
        recs.append(dict(metric=c, n=int(d.notna().sum()),
                         max_abs_diff=float(d.max()),
                         n_mismatch=int((d > 1e-9).sum())))
    chk = pd.DataFrame(recs)
    chk.to_csv(os.path.join(out, "reference_check.csv"), index=False)
    print("\n" + "=" * 70)
    print("reproduction of the released ladder (learned alpha, a_init = 0)")
    print("=" * 70)
    print(chk.to_string(index=False))
    bad = int(chk.n_mismatch.sum())
    print(f"\n{'OK -- the patch changed nothing' if bad == 0 else f'** {bad} MISMATCHES **'}"
          f"  ({len(m)} rows compared)")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="default")
    ap.add_argument("--alphas", default="0,0.25,0.5,0.6931,1.0",
                    help="fixed alpha values to sweep (not raw a)")
    ap.add_argument("--stages", default="S2,S3,S5,S6",
                    help="S2 is the cumulative-ladder reference for S3 and is "
                         "independent of alpha, so it doubles as a control: "
                         "its metrics must not move across the sweep")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/ext_full/alpha_ablation")
    ap.add_argument("--reference", action="store_true",
                    help="first rerun the released configuration and diff it")
    ap.add_argument("--fixed-epochs", action="store_true",
                    help="disable early stopping so every alpha gets the same "
                         "number of gradient steps; separates 'more shock "
                         "weight' from 'less training'")
    ap.add_argument("--dump-preds", action="store_true",
                    help="write preds_seed*.npz per alpha, in the layout the "
                         "calibration and cost tools expect")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    keys = expand(a.datasets)
    stages = tuple(s.strip() for s in a.stages.split(",") if s.strip())
    alphas = [float(v) for v in a.alphas.split(",")]

    if a.reference:
        if reference_check(keys, a.seeds, stages, a.tau, a.device, a.out):
            raise SystemExit("reproduction check failed -- stopping before the "
                             "ablation, because its numbers would not be "
                             "comparable to the released ones.")

    pat = LADDER_EPOCHS if a.fixed_epochs else None
    if a.fixed_epochs:
        print(f"early stopping disabled: patience = {pat} = the epoch budget")
    dump_root = os.path.join(a.out, "dumps") if a.dump_preds else None
    df = run_grid(keys, alphas, a.seeds, stages, a.tau, a.device, True,
                  patience=pat, dump_root=dump_root)
    # Write a grid-tagged copy as well as the plain name.  A later run with a
    # different grid overwrites the plain file, and a lost per-seed dump cannot
    # be re-derived from the summary -- the paired tests need the rows.
    tag = "-".join(f"{v:g}" for v in alphas)
    df.to_csv(os.path.join(a.out, f"ladder_alpha_perseed__{tag}.csv"),
              index=False)
    df.to_csv(os.path.join(a.out, "ladder_alpha_perseed.csv"), index=False)

    g = (df.groupby(["dataset", "Stage", "alpha_target"])
           .agg(**{"MASE-1": ("MASE-1", "mean"),
                   "Shock MASE-1": ("Shock MASE-1", "mean"),
                   "MAE": ("MAE", "mean"),
                   "Shock MAE": ("Shock MAE", "mean"),
                   "n_seeds": ("seed", "nunique")})
           .reset_index())
    g.to_csv(os.path.join(a.out, f"ladder_alpha_summary__{tag}.csv"), index=False)
    g.to_csv(os.path.join(a.out, "ladder_alpha_summary.csv"), index=False)

    for metric in ("MASE-1", "Shock MASE-1"):
        print("\n" + "=" * 70)
        print(f"{metric} by fixed alpha  (seed mean)")
        print("=" * 70)
        print(g.pivot_table(index=["dataset", "Stage"], columns="alpha_target",
                            values=metric)
               .to_string(float_format=lambda v: f"{v:.4f}"))

    # Invariant: at alpha = 0 the S3 objective IS the S2 objective, and every
    # other knob is shared, so the two stages must agree exactly.  A drift here
    # means something outside alpha differs between them and the sweep no
    # longer isolates the objective.
    if {"S2", "S3"} <= set(stages) and 0.0 in alphas:
        z = df[(df.alpha_target == 0.0) & (df.Stage.isin(["S2", "S3"]))]
        w = z.pivot_table(index=["dataset", "seed"], columns="Stage",
                          values=["MASE-1", "Shock MASE-1", "stop_epoch"])
        gaps = {m: float((w[(m, "S3")] - w[(m, "S2")]).abs().max())
                for m in ("MASE-1", "Shock MASE-1", "stop_epoch")}
        worst = max(gaps.values())
        print("\n" + "=" * 70)
        print("invariant: S3 at alpha = 0 must equal S2 exactly")
        print("=" * 70)
        for m, v in gaps.items():
            print(f"  max |S3 - S2|  {m:14s} {v:.3g}")
        verdict = ("OK" if worst < 1e-9 else
                   "** BROKEN: alpha is not the only difference "
                   "between S2 and S3 **")
        print(f"  -> {verdict}  ({len(w)} dataset-seed pairs)")

    # The headline number: how much does alpha move anything?
    print("\n" + "=" * 70)
    print("spread across the alpha grid, as a fraction of the stage's own level")
    print("=" * 70)
    for metric in ("MASE-1", "Shock MASE-1"):
        sp = (g.groupby(["dataset", "Stage"])[metric]
                .agg(lambda v: (v.max() - v.min()) / v.mean()))
        sp = sp[[s not in ("S2",) for s in sp.index.get_level_values("Stage")]]
        print(f"{metric:14s} median {sp.median() * 100:5.2f}%   "
              f"max {sp.max() * 100:5.2f}%  ({sp.idxmax()})")

    print(f"\nwrote {a.out}/ladder_alpha_perseed.csv, ladder_alpha_summary.csv")


if __name__ == "__main__":
    main()
