"""
Shock-threshold sensitivity (extension, Study 3).

The v1 manuscript fixes the shock threshold at tau = 2.0 throughout and lists
the absence of a threshold sweep as an explicit limitation: "the sensitivity of
the framework to alternative shock-threshold values has not been systematically
evaluated. Therefore, the robustness of the reported shock-specific findings to
the threshold choice remains to be established." This driver establishes it.

The threshold is not a reporting convention. It enters the method in three
places at once:

1. it defines the shock-only evaluation subset, and therefore how many targets
   the shock-specific numbers are computed from;
2. it defines the training labels ``s_t`` that the adaptive shock-aware loss
   (S3) up-weights and the shock-probability head (S4) is trained against;
3. through those labels it changes what the heteroscedastic stage sees as a
   high-variance region, and hence what the risk rule reacts to.

So a threshold sweep is not a robustness check bolted onto a fixed result -- it
re-runs the method. Raising tau shrinks the shock class toward zero, which
makes the shock-only estimate noisier while making each labelled event more
extreme; the two effects push shock-region error in opposite directions and
only a sweep shows which dominates.

What the output should be read for: whether the SIGN of each component's
shock-region effect is stable across tau, not whether the magnitude is. The
magnitude is expected to move, because the subset it is computed on changes.

Usage:
    python run_tau_sensitivity.py --datasets default --taus 1.5,2.0,2.5,3.0 \
        --seeds 0,1,2,3,4
"""
import argparse
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.datasets import expand, resolve, screen_series
from src.pipeline import prep, stage_ladder
from src.stats_utils import report_table
from src.train_utils import get_device

METRICS = ["MAE", "MASE-1", "Shock MAE", "Shock MASE-1", "Shock N"]


def run(datasets, taus, seeds, device, out, stages):
    rows, screen = [], []
    for key in datasets:
        spec = resolve(key)
        if not os.path.exists(spec.path):
            print(f"[{key}] SKIP - {spec.path} not found")
            continue
        for tau in taus:
            c = prep(spec, tau=tau, W=spec.main_window)
            screen.append(dict(dataset=key, tau=tau, n_test=c["n_test"],
                               n_test_shocks=c["n_test_shocks"],
                               train_shock_rate=float(np.mean(c["s_tr"]) * 100)))
            print(f"\n[{key}] tau={tau}: {c['n_test_shocks']} evaluable shock "
                  f"targets of {c['n_test']} test windows "
                  f"(train shock rate {np.mean(c['s_tr']) * 100:.2f}%)")
            if c["n_test_shocks"] < 3:
                print("    fewer than 3 shock targets: stages are still run, but "
                      "the shock-only columns are reported as not evaluable")
            for seed in seeds:
                t0 = time.time()
                df, _ = stage_ladder(spec, tau=tau, device=device, seed=seed,
                                     stages=stages)
                rows.append(df)
                print(f"    seed {seed}: {time.time() - t0:.0f}s")
    raw = pd.concat(rows, ignore_index=True)
    raw.to_csv(os.path.join(out, "raw_tau_perseed.csv"), index=False)
    scr = pd.DataFrame(screen)
    scr.to_csv(os.path.join(out, "tau_shock_counts.csv"), index=False)
    return raw, scr


def summarize(raw, out):
    tab = report_table(raw, ["dataset", "tau", "Stage", "Configuration"], METRICS)
    tab.to_csv(os.path.join(out, "paper_ext_table_tau_ladder.csv"), index=False)

    # marginal effect of each component, per tau: stage vs the stage before it
    prev = {"S2": "S1", "S3": "S2", "S4": "S3", "S5": "S4", "S6": "S5"}
    present = set(raw.Stage)
    rows = []
    for (key, tau), sub in raw.groupby(["dataset", "tau"], sort=False):
        for stage, ref in [(s, prev[s]) for s in ("S2", "S3", "S4", "S5", "S6")
                           if s in present and prev.get(s) in present]:
            for metric in ("MAE", "Shock MAE"):
                piv = sub.pivot_table(index="seed", columns="Stage", values=metric)
                if ref not in piv or stage not in piv:
                    continue
                pair = piv[[ref, stage]].dropna()
                if not len(pair):
                    continue
                d = (pair[stage] - pair[ref]).values
                rows.append(dict(dataset=key, tau=tau, Stage=stage, Reference=ref,
                                 Metric=metric, seeds=len(d),
                                 **{"Relative change (%)":
                                    float(d.mean() / pair[ref].mean() * 100),
                                    "Improves": bool(d.mean() < 0),
                                    "Improves in k/n seeds":
                                        f"{int((d < 0).sum())}/{len(d)}"}))
    eff = pd.DataFrame(rows)
    eff.to_csv(os.path.join(out, "tau_component_effects.csv"), index=False)

    # the question the sweep exists to answer: is the SIGN stable across tau?
    stab = []
    for (key, stage, metric), sub in eff.groupby(["dataset", "Stage", "Metric"],
                                                 sort=False):
        signs = sub.sort_values("tau")["Improves"].tolist()
        taus = sub.sort_values("tau")["tau"].tolist()
        vals = sub.sort_values("tau")["Relative change (%)"].tolist()
        stab.append({
            "dataset": key, "Stage": stage, "Metric": metric,
            "taus": ",".join(str(t) for t in taus),
            "Improves at k/n thresholds": f"{sum(signs)}/{len(signs)}",
            "Sign stable": len(set(signs)) == 1,
            "Relative change by tau (%)":
                "; ".join(f"{t}:{v:+.1f}" for t, v in zip(taus, vals)),
        })
    stability = pd.DataFrame(stab)
    stability.to_csv(os.path.join(out, "paper_ext_table_tau_stability.csv"),
                     index=False)
    return tab, eff, stability


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="default")
    ap.add_argument("--taus", default="1.5,2.0,2.5,3.0")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--stages", default="S1,S2,S3,S4,S5,S6")
    ap.add_argument("--out", default="results/tau")
    args = ap.parse_args()

    taus = [float(t) for t in args.taus.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    stages = tuple(s.strip() for s in args.stages.split(","))
    datasets = expand(args.datasets)
    os.makedirs(args.out, exist_ok=True)
    device = get_device()
    print(f"Device: {device} | datasets={datasets} | taus={taus} | seeds={seeds}")
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(dict(datasets=datasets, taus=taus, seeds=seeds,
                       stages=list(stages)), f, indent=2)

    raw, scr = run(datasets, taus, seeds, device, args.out, stages)
    tab, eff, stability = summarize(raw, args.out)

    pd.set_option("display.width", 220)
    print("\n" + "=" * 78)
    print("  EVALUABLE SHOCK TARGETS BY THRESHOLD")
    print("=" * 78)
    print(scr.to_string(index=False))
    print("\n" + "=" * 78)
    print("  COMPONENT EFFECT BY THRESHOLD")
    print("=" * 78)
    print(eff.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n" + "=" * 78)
    print("  SIGN STABILITY ACROSS THRESHOLDS")
    print("=" * 78)
    print(stability.to_string(index=False))
    print(f"\nDone. Artifacts in {args.out}")


if __name__ == "__main__":
    main()
