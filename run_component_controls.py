"""Standalone and crossed component controls (reviewer 1, point 6).

The ladder is cumulative: S3 = S2 + shock-aware loss, S4 = S3 + probability
head, S5 = S4 + heteroscedastic objective.  Each component is therefore only
ever measured on top of the ones before it, so the table cannot say whether a
component works on its own or only in that company.  The reviewer asks for
standalone and crossed controls, and for S2's two changes -- input window and
target -- to be separated.

Part A: the input/target decomposition of S2
--------------------------------------------
`prep`'s `use_delta` switches the input window AND the target together.  With
`use_delta_x` and `use_delta_y` they move independently, giving four cells:

    x=level, y=level   the released S1
    x=Delta, y=Delta   the released S2
    x=level, y=Delta   target differenced, input left alone
    x=Delta, y=level   input differenced, target left alone

Reconstruction follows the target, so the two mixed cells are scored on exactly
the same test targets as the other two.  This is what separates "differencing
the thing we predict" from "differencing what we look at".

Part B: the 2 x 2 x 2 factorial over the three shock-aware components
----------------------------------------------------------------------
All eight cells are reachable with switches that already exist:

    shock-aware loss   off = freeze_alpha with alpha ~ 0;  on = learned alpha
    probability head   with_head
    heteroscedastic    heteroscedastic

The ladder visits only four of them (000 = S2, 100 = S3, 110 = S4, 111 = S5).
One confound has to be removed first: the released ladder switches backbone with
the component (RNNForecaster for S2/S3, ProposedGRU for S4/S5), so
`force_proposed` holds ProposedGRU across all eight cells and ignores the heads a
cell does not use.  Cells 000 and 100 therefore do NOT reproduce the released
S2 and S3 exactly, and are labelled accordingly -- that difference is the
backbone, measured rather than assumed.

Outputs (--out results/ext_full/component_controls):
  decomposition_perseed.csv   part A, one row per dataset x cell x seed
  factorial_perseed.csv       part B, one row per dataset x cell x seed
  component_effects.csv       main effects and interactions from the factorial

Usage
  python run_component_controls.py --seeds 5
  python run_component_controls.py --seeds 5 --part A
"""
import argparse
import itertools
import math
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.datasets import expand, resolve                              # noqa: E402
from src.models import RNNForecaster                                  # noqa: E402
from src.pipeline import (LADDER_EPOCHS, PATIENCE, _fit_shock_variant,  # noqa: E402
                          denorm, prep, score, to_level)
from src.train_utils import loader, predict_point, set_seed, train_point  # noqa: E402

A_OFF = -30.0          # softplus(-30) ~ 1e-13: the weighting is off


def decomposition(spec, seed, device, tau):
    """Part A: four (input, target) representation cells."""
    out = []
    for ux, uy in itertools.product([False, True], repeat=2):
        set_seed(seed)
        c = prep(spec, None, None, tau, spec.main_window, horizon=1,
                 use_delta_x=ux, use_delta_y=uy)
        m = train_point(RNNForecaster("gru"), loader(c["Xtr"], c["ytr"]), device,
                        epochs=LADDER_EPOCHS, patience=PATIENCE,
                        val=(c["Xva"], c["yva"]))
        pred = to_level(denorm(predict_point(m, c["Xte"], device), c), c)
        r = dict(dataset=spec.key, seed=seed,
                 input="Delta" if ux else "level",
                 target="Delta" if uy else "level",
                 cell=("x=Delta" if ux else "x=level") +
                      (", y=Delta" if uy else ", y=level"),
                 equals=("released S2" if (ux and uy) else
                         "released S1" if (not ux and not uy) else "new control"),
                 stop_epoch=getattr(m, "stop_epoch", float("nan")))
        r.update(score(c, pred))
        out.append(r)
    return out


def factorial(spec, seed, device, tau, lam_bce):
    """Part B: 2x2x2 over shock loss, probability head, heteroscedastic."""
    set_seed(seed)
    c = prep(spec, None, None, tau, spec.main_window, use_delta=True, horizon=1)
    s_tr = c["s_tr"]
    dl = loader(c["Xtr"], c["ytr"], s=s_tr, bs=64)
    pos_w = torch.tensor([(len(s_tr) - s_tr.sum()) / max(s_tr.sum(), 1)],
                         dtype=torch.float32, device=device)
    out = []
    for sl, hd, het in itertools.product([0, 1], repeat=3):
        mu, _, _, _, ep = _fit_shock_variant(
            c, dl, pos_w, device, seed, LADDER_EPOCHS, lam_bce,
            heteroscedastic=bool(het), with_head=bool(hd),
            patience=PATIENCE, force_proposed=True,
            a_init=0.0 if sl else A_OFF, freeze_alpha=not sl)
        code = f"{sl}{hd}{het}"
        ladder = {"000": "S2 (different backbone)", "100": "S3 (different backbone)",
                  "110": "S4", "111": "S5"}.get(code, "")
        r = dict(dataset=spec.key, seed=seed, cell=code, shock_loss=sl,
                 head=hd, heteroscedastic=het, ladder_equivalent=ladder,
                 stop_epoch=ep)
        r.update(score(c, to_level(denorm(mu, c), c)))
        out.append(r)
    return out


def effects(df, metric):
    """Main effects and two-way interactions, paired within dataset and seed."""
    recs = []
    key = ["dataset", "seed"]
    piv = df.pivot_table(index=key, columns="cell", values=metric)
    need = [f"{a}{b}{c}" for a in "01" for b in "01" for c in "01"]
    if not all(n in piv.columns for n in need):
        return pd.DataFrame()
    v = {n: piv[n] for n in need}

    def contrast(name, plus, minus):
        d = (sum(v[p] for p in plus) / len(plus)
             - sum(v[m] for m in minus) / len(minus))
        rel = 100 * d / (sum(v[m] for m in minus) / len(minus))
        from scipy import stats
        t = stats.ttest_1samp(rel.dropna(), 0.0)
        h = (stats.t.ppf(0.975, len(rel.dropna()) - 1)
             * rel.std(ddof=1) / math.sqrt(len(rel.dropna())))
        recs.append(dict(metric=metric, effect=name, n=int(len(rel.dropna())),
                         mean_pct=float(rel.mean()), lo=float(rel.mean() - h),
                         hi=float(rel.mean() + h), p=float(t.pvalue)))

    contrast("shock loss (main)", ["100", "101", "110", "111"],
             ["000", "001", "010", "011"])
    contrast("head (main)", ["010", "011", "110", "111"],
             ["000", "001", "100", "101"])
    contrast("heteroscedastic (main)", ["001", "011", "101", "111"],
             ["000", "010", "100", "110"])
    contrast("loss x head", ["110", "111", "000", "001"],
             ["100", "101", "010", "011"])
    contrast("loss x het", ["101", "111", "000", "010"],
             ["100", "110", "001", "011"])
    contrast("head x het", ["011", "111", "000", "100"],
             ["010", "110", "001", "101"])
    return pd.DataFrame(recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="default")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--lam-bce", type=float, default=0.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/ext_full/component_controls")
    ap.add_argument("--part", default="AB", choices=["A", "B", "AB"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    keys = expand(a.datasets)

    if "A" in a.part:
        rows = []
        jobs = [(k, s) for k in keys for s in range(a.seeds)]
        for i, (k, sd) in enumerate(jobs, 1):
            spec = resolve(k)
            print(f"[A {i:3d}/{len(jobs)}] {spec.key:16s} seed={sd}", flush=True)
            r = decomposition(spec, sd, a.device, a.tau)
            rows += r
            for x in r:
                print(f"           {x['cell']:22s} {x['equals']:12s} "
                      f"MASE-1 {x['MASE-1']:.4f}  Shock MASE-1 "
                      f"{x['Shock MASE-1']:.4f}", flush=True)
        d = pd.DataFrame(rows)
        d.to_csv(os.path.join(a.out, "decomposition_perseed.csv"), index=False)

        # The two unmixed cells must reproduce the released S1 and S2 exactly:
        # with use_delta_x == use_delta_y the construction is the one prep
        # already used.  If they do not, the new parameters changed something
        # and nothing else in part A is comparable to the paper.
        ref = "results/ext_full/crossdataset/raw_ladder_perseed.csv"
        if os.path.exists(ref):
            old_ = pd.read_csv(ref)
            old_ = old_[(old_.horizon == 1) & (old_.tau == a.tau)]
            print("\n" + "=" * 92)
            print("PART A reproduction check against the released ladder")
            print("=" * 92)
            worst = 0.0
            for cell, stage in (("x=level, y=level", "S1"),
                                ("x=Delta, y=Delta", "S2")):
                m = (d[d.cell == cell]
                     .merge(old_[old_.Stage == stage], on=["dataset", "seed"],
                            suffixes=("_new", "_old")))
                if m.empty:
                    print(f"  {cell:18s} -> {stage}: no overlapping rows")
                    continue
                for col in ("MAE", "MASE-1", "Shock MAE", "stop_epoch"):
                    cn, co = f"{col}_new", f"{col}_old"
                    if cn not in m or co not in m:
                        continue
                    gap = float((m[cn].astype(float)
                                 - m[co].astype(float)).abs().max())
                    worst = max(worst, gap)
                    print(f"  {cell:18s} -> {stage}  {col:11s} "
                          f"max |diff| {gap:.3g}")
            print(f"\n  {'OK -- the new parameters changed nothing' if worst < 1e-9 else '** MISMATCH: part A is not comparable to the paper **'}")

        print("\n" + "=" * 92)
        print("PART A  input/target decomposition of S2 (seed mean)")
        print("=" * 92)
        for m in ("MASE-1", "Shock MASE-1"):
            print(f"\n-- {m} --")
            print(d.pivot_table(index="dataset", columns="cell", values=m)
                   .to_string(float_format=lambda v: f"{v:.4f}"))

    if "B" in a.part:
        rows = []
        jobs = [(k, s) for k in keys for s in range(a.seeds)]
        for i, (k, sd) in enumerate(jobs, 1):
            spec = resolve(k)
            print(f"[B {i:3d}/{len(jobs)}] {spec.key:16s} seed={sd}", flush=True)
            r = factorial(spec, sd, a.device, a.tau, a.lam_bce)
            rows += r
            for x in r:
                print(f"           {x['cell']} {x['ladder_equivalent']:24s} "
                      f"MASE-1 {x['MASE-1']:.4f}  Shock MASE-1 "
                      f"{x['Shock MASE-1']:.4f}", flush=True)
        d = pd.DataFrame(rows)
        d.to_csv(os.path.join(a.out, "factorial_perseed.csv"), index=False)
        print("\n" + "=" * 92)
        print("PART B  2x2x2 factorial, cells are (shock loss)(head)"
              "(heteroscedastic)")
        print("=" * 92)
        for m in ("MASE-1", "Shock MASE-1"):
            print(f"\n-- {m} (seed mean) --")
            print(d.pivot_table(index="dataset", columns="cell", values=m)
                   .to_string(float_format=lambda v: f"{v:.4f}"))
        eff = pd.concat([effects(d, m) for m in ("MASE-1", "Shock MASE-1")],
                        ignore_index=True)
        eff.to_csv(os.path.join(a.out, "component_effects.csv"), index=False)
        print("\n" + "=" * 92)
        print("MAIN EFFECTS AND INTERACTIONS, % change (negative = better)")
        print("=" * 92)
        for m, g in eff.groupby("metric"):
            print(f"\n-- {m} --")
            for _, r in g.iterrows():
                star = "*" if r.p < 0.05 else " "
                print(f"  {r.effect:26s} {r.mean_pct:+7.3f}%  "
                      f"95% CI [{r.lo:+7.3f}, {r.hi:+7.3f}]  p {r.p:.4g} {star}")

    print(f"\nwrote artifacts in {a.out}")


if __name__ == "__main__":
    main()
