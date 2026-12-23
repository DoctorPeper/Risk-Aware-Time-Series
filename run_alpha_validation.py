"""Study 10 -- select the shock weight on validation, then re-run S3-S6.

Studies 8 and 9 established two things about alpha. It is not learned: for a
nonnegative base loss d(loss)/d(alpha) >= 0 holds by construction, so the
weight can only anneal downward from its initialization, and where it stops is
set by the optimizer step budget rather than by the data
(Spearman(steps, alpha_final) = -0.967). And it is not inert: with the epoch
budget held fixed, a sweep over fixed values moves shock-region accuracy
substantially while never improving global accuracy.

Together those leave the manuscript reporting results for a weight that was
neither learned nor chosen. Reviewer 1's first point asks for the obvious
remedy: treat alpha as a hyperparameter, select it on validation, and repeat
every comparison that depends on it. That is what this runner does.

The protocol, and why each piece of it is there:

  * alpha is fixed (``freeze_alpha=True``) and swept over a grid. Nothing else
    changes -- seed, optimizer, epoch budget, stopping rule and scoring are the
    released ones -- so a difference across the grid is a difference in alpha.
  * ``score_val=True`` scores the held-out monitoring slice in the same pass.
    The slice is the final 20% of the development period (16% of the series);
    no test observation enters it, and it is the same slice early stopping
    already monitors. Selection therefore costs no extra training.
  * Selection happens per (dataset, seed) on a validation criterion, and the
    test metrics at the selected alpha are read off afterwards. The test
    period is never consulted to choose anything.
  * Two criteria are reported side by side, because the sweep's central finding
    is that alpha trades one for the other: ``Val MASE-1`` (global) and
    ``Val Shock MASE-1`` (shock region). A reader who cares about rare events
    and a reader who cares about average accuracy would select differently,
    and saying so is more honest than picking one and calling it "the"
    selection.
  * The released learned-alpha configuration is run as an extra arm, so the
    comparison "validation-selected vs what the paper reported" is paired at
    the seed level rather than taken against a published mean.

What the output supports, and what it does not. It supports a statement of the
form "selected on validation, alpha = a* for this network, and at that value
S3-S6 read as follows". It does not turn alpha into an adaptive mechanism; the
sweep is an ablation of a constant. The manuscript should say the former.

Outputs (--out results/ext_full/alpha_validation):
  sweep_perseed.csv      every (dataset, alpha, seed, stage) with both the
                         validation and the test metric block
  selection.csv          the alpha chosen per (dataset, seed, criterion) and
                         the test metrics at that choice
  comparison.csv         validation-selected vs released learned-alpha, paired
                         over seeds, with a 95% CI and a paired t-test

Usage
  python run_alpha_validation.py --device cuda --seeds 1          # smoke test
  python run_alpha_validation.py --device cuda --seeds 5          # the study
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.datasets import expand
from src.pipeline import LADDER_EPOCHS, stage_ladder

# Metrics compared between arms. Both representations of the same comparison
# are kept: the scale-free ratio the paper quotes and the absolute error it is
# derived from, because a ratio can move when the denominator does.
TEST_METRICS = ("MASE-1", "Shock MASE-1", "MAE", "Shock MAE")
VAL_METRICS = ("Val MASE-1", "Val Shock MASE-1")
# Alpha is selected on the validation slice by one of these. They are reported
# separately rather than combined: the sweep's finding is that they disagree.
CRITERIA = {"global": "Val MASE-1", "shock": "Val Shock MASE-1"}
# Stages that depend on alpha. S2 is alpha-independent and is carried as a
# control: its metrics must not move across the grid, which is the check that
# the sweep is varying alpha and nothing else.
ALPHA_STAGES = ("S3", "S4", "S5", "S6")


def a_for(alpha):
    """Raw parameter a with softplus(a) = alpha.

    alpha = 0 is not attainable exactly -- softplus is strictly positive -- so
    it is represented by a large negative a, for which softplus underflows to
    0 in float32 and the weighted loss becomes literally the squared error S2
    minimises. That identity is the sweep's own correctness check.
    """
    alpha = float(alpha)
    if not math.isfinite(alpha):
        raise ValueError(f"alpha must be finite, got {alpha!r}")
    if alpha <= 0.0:
        return -30.0
    return math.log(math.expm1(alpha))


def run_grid(keys, alphas, seeds, stages, tau, device, patience):
    """Sweep fixed alpha, plus the released learned-alpha arm, with validation
    scoring switched on."""
    rows = []
    # (alpha_target, freeze) -- None marks the released configuration, whose
    # alpha is whatever the step budget leaves it at
    arms = [(al, True) for al in alphas] + [(None, False)]
    for key in keys:
        for alpha_target, freeze in arms:
            a0 = a_for(alpha_target) if freeze else 0.0
            name = (f"alpha={alpha_target:g}" if freeze else "learned (released)")
            for sd in range(seeds):
                print(f"[{key}] {name} seed {sd}", flush=True)
                df, _ = stage_ladder(key, tau=tau, device=device, seed=sd,
                                     stages=stages, score_val=True,
                                     a_init=a0, freeze_alpha=freeze,
                                     patience=patience)
                df["alpha_target"] = (float(alpha_target) if freeze
                                      else float("nan"))
                df["arm"] = "fixed" if freeze else "learned"
                rows.append(df)
    return pd.concat(rows, ignore_index=True)


def control_check(df):
    """S2 does not depend on alpha, so its metrics must be identical across the
    whole grid at a given seed. A violation means the sweep is moving something
    other than alpha and no ablation number below can be trusted."""
    if "S2" not in set(df.Stage):
        print("  (S2 not in --stages; alpha-independence control skipped)")
        return False
    bad = 0
    s2 = df[df.Stage == "S2"]
    for (key, sd), g in s2.groupby(["dataset", "seed"]):
        for m in TEST_METRICS:
            spread = float(g[m].max() - g[m].min())
            scale = max(abs(float(g[m].mean())), 1e-12)
            if spread / scale > 1e-9:
                print(f"  FAIL {key} seed {sd} {m}: spread {spread:.3e}")
                bad += 1
    if bad:
        print(f"  alpha-independence control FAILED in {bad} cell(s)")
    else:
        print(f"  alpha-independence control OK "
              f"({len(s2.groupby(['dataset', 'seed']))} cells, S2 invariant)")
    return bool(bad)


def select(df):
    """Choose alpha per (dataset, seed, criterion) on validation, then read the
    test metrics at that choice.

    Selection uses the stage the criterion is about. A single alpha is shared
    by S3-S6 in any one run, so it is selected once per run on S3 -- the stage
    the weighting is introduced at -- and then applied to every later stage.
    Selecting separately per stage would let each stage pick its own alpha,
    which is a different and weaker protocol than the one the paper would
    describe.
    """
    out = []
    fixed = df[df.arm == "fixed"]
    for (key, sd), g in fixed.groupby(["dataset", "seed"]):
        sel_src = g[g.Stage == "S3"]
        if sel_src.empty:
            continue
        for cname, col in CRITERIA.items():
            if col not in sel_src or sel_src[col].isna().all():
                continue
            best = sel_src.loc[sel_src[col].idxmin(), "alpha_target"]
            at = g[np.isclose(g.alpha_target, best)]
            for _, r in at.iterrows():
                rec = dict(dataset=key, seed=sd, criterion=cname,
                           criterion_col=col, alpha_selected=float(best),
                           Stage=r.Stage)
                rec.update({m: r[m] for m in TEST_METRICS if m in r})
                rec.update({m: r[m] for m in VAL_METRICS if m in r})
                out.append(rec)
    return pd.DataFrame(out)


def compare(sel, df):
    """Validation-selected alpha against the released learned-alpha arm, paired
    over seeds within a network."""
    rel = df[df.arm == "learned"].set_index(["dataset", "seed", "Stage"])
    out = []
    for (key, cname, stage), g in sel.groupby(["dataset", "criterion", "Stage"]):
        for m in TEST_METRICS:
            a, b = [], []
            for _, r in g.iterrows():
                k = (key, r.seed, stage)
                if k in rel.index and m in rel.columns:
                    a.append(float(r[m]))
                    b.append(float(rel.loc[k, m]))
            if len(a) < 2:
                continue
            a, b = np.asarray(a), np.asarray(b)
            rel_pct = 100.0 * (a - b) / b
            t = stats.ttest_rel(a, b)
            h = (stats.t.ppf(0.975, len(rel_pct) - 1)
                 * rel_pct.std(ddof=1) / np.sqrt(len(rel_pct)))
            out.append(dict(
                dataset=key, criterion=cname, Stage=stage, metric=m, n=len(a),
                alpha_selected=float(g.alpha_selected.mean()),
                selected_mean=float(a.mean()), released_mean=float(b.mean()),
                rel_change_pct=float(rel_pct.mean()),
                ci_lo=float(rel_pct.mean() - h), ci_hi=float(rel_pct.mean() + h),
                p_value=float(t.pvalue)))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="default")
    ap.add_argument("--alphas", default="0,0.25,0.5,0.6931,1.0,2.0,4.0",
                    help="fixed alpha values to select among (not raw a)")
    ap.add_argument("--stages", default="S2,S3,S4,S5,S6",
                    help="S2 is alpha-independent and is the control")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/ext_full/alpha_validation")
    ap.add_argument("--fixed-epochs", action="store_true",
                    help="disable early stopping so every alpha gets the same "
                         "number of gradient steps. Study 9 showed this "
                         "matters: without it a large alpha also means fewer "
                         "epochs, and 'more shock weight' cannot be separated "
                         "from 'less training'. Recommended.")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    keys = expand(a.datasets)
    stages = tuple(s.strip() for s in a.stages.split(",") if s.strip())
    alphas = [float(v) for v in a.alphas.split(",")]
    pat = LADDER_EPOCHS if a.fixed_epochs else None
    if a.fixed_epochs:
        print(f"early stopping disabled: patience = {pat} = the epoch budget")

    df = run_grid(keys, alphas, a.seeds, stages, a.tau, a.device, pat)
    df.to_csv(os.path.join(a.out, "sweep_perseed.csv"), index=False)

    print("\n== control ==")
    control_check(df)

    sel = select(df)
    sel.to_csv(os.path.join(a.out, "selection.csv"), index=False)
    print("\n== alpha selected on validation ==")
    if not sel.empty:
        pick = (sel[sel.Stage == "S3"]
                .groupby(["dataset", "criterion"])["alpha_selected"]
                .agg(["mean", "min", "max", "count"]))
        print(pick.round(4).to_string())

    cmp_ = compare(sel, df)
    cmp_.to_csv(os.path.join(a.out, "comparison.csv"), index=False)
    print("\n== validation-selected vs released learned alpha "
          "(negative = selected is better) ==")
    if not cmp_.empty:
        for cname in cmp_.criterion.unique():
            print(f"-- selected on {cname} --")
            sub = cmp_[(cmp_.criterion == cname)
                       & cmp_.metric.isin(("MASE-1", "Shock MASE-1"))]
            for _, r in sub.iterrows():
                star = "*" if r.p_value < 0.05 else " "
                print(f"  {star} {r.dataset:16s} {r.Stage} {r.metric:14s} "
                      f"alpha={r.alpha_selected:6.3f} "
                      f"{r.rel_change_pct:+7.2f}% "
                      f"[{r.ci_lo:+.2f},{r.ci_hi:+.2f}] p={r.p_value:.3g}")

    print(f"\nwrote {a.out}/sweep_perseed.csv, selection.csv, comparison.csv")


if __name__ == "__main__":
    main()
