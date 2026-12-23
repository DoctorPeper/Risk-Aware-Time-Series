"""Study 13 -- per-observation errors for all 84 series, for a block bootstrap.

The pooled sign test over the 84 shock-eligible series treats them as
independent. They are not: series of one network can respond to the same
events. Measuring the sharing directly gave a Kish effective count of about 41
rather than 84, which moves the pooled p-value from 0.012 to 0.117. Reviewer
1's seventh point asks for the proper treatment rather than a correction
factor: a bootstrap that resamples contiguous blocks of TIME, so that whatever
dependence exists between series at the same moment is preserved inside each
resampled block.

That cannot be done from the aggregated per-series results, which hold one
number per series. It needs the per-observation errors, with timestamps, so
that series can be aligned on a common calendar. This runner produces them.

It writes dumps only; no statistic is computed here. The bootstrap itself is
CPU work and lives in ``tools/analyze_block_bootstrap.py``, so that the
resampling scheme can be changed and re-run without touching the GPU.

Scope. Only the contrast the pooled test is about is needed, so the default is
stages S1 and S2 -- the level model and the Delta-series model. That halves the
cost of the released cross-series study, which trained S1-S4. Add stages if a
later analysis needs them; the dump schema does not change.

Confidentiality. The dumps contain reconstructed traffic LEVELS, which for the
enterprise network are proprietary. ``*.npz`` is blocked by .gitignore and
``check_before_push.py`` rejects them by path; they are analysis inputs that
stay on the machine that produced them, and only the bootstrap's summary
statistics are releasable.

Layout, one file per (series, seed):
  <out>/dumps/<dataset>/<region>__<traffic>/preds_seed<k>.npz
with the keys stage_ladder returns -- s1_level, s2_level, y_true_level, base,
valid, shock, tgt, dates, denom1, denom_s -- plus the series identifiers. The
calendar alignment uses ``dates``; ``tgt`` is carried so a target can be traced
back to its position in the original series.

Usage
  python run_crossseries_dumps.py --device cuda --seeds 1 --max-series 3
  python run_crossseries_dumps.py --device cuda --seeds 5
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.datasets import expand, resolve, screen_series
from src.pipeline import stage_ladder


def safe(name):
    """A filesystem-safe form of a region/traffic identifier."""
    return "".join(ch if (ch.isalnum() or ch in "-_.") else "_"
                   for ch in str(name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="default")
    ap.add_argument("--stages", default="S1,S2",
                    help="the pooled sign test is about the S1->S2 contrast; "
                         "training more stages costs GPU time the bootstrap "
                         "does not use")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--min-shocks", type=int, default=10,
                    help="the released screening threshold; 84 series pass it")
    ap.add_argument("--max-series", type=int, default=0,
                    help="cap per dataset, for a smoke test")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/ext_full/crossseries_dumps")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    stages = tuple(s.strip() for s in a.stages.split(",") if s.strip())
    keys = expand(a.datasets)

    index, rows = [], []
    for key in keys:
        spec = resolve(key)
        scr = screen_series(spec, tau=a.tau, min_test_shocks=a.min_shocks)
        # The screening column is ``Included`` (capital I), as
        # src.datasets.screen_series writes it. An earlier version of this
        # runner tested for a lowercase "include" and silently fell back to
        # the UNSCREENED frame when it was absent, which dumped all 109
        # series instead of the 84 that pass -- including series with zero
        # shock targets, on which a shock-region statistic is meaningless.
        # Fail loudly instead of guessing: a silent superset is worse than a
        # crash, because it produces numbers that look fine.
        if "Included" not in scr.columns:
            raise SystemExit(
                f"screen_series returned no 'Included' column for {key} "
                f"(got {list(scr.columns)}). Refusing to dump an unscreened "
                f"series set.")
        inc = scr[scr["Included"]]
        if a.max_series:
            inc = inc.head(a.max_series)
        print(f"\n[{key}] {len(inc)} series", flush=True)

        for n, row in enumerate(inc.itertuples(), 1):
            sub = os.path.join(a.out, "dumps", key,
                               f"{safe(row.Region)}__{safe(row.Traffic)}")
            os.makedirs(sub, exist_ok=True)
            for sd in range(a.seeds):
                print(f"  ({n}/{len(inc)}) {row.Region} {row.Traffic} "
                      f"seed {sd}", flush=True)
                df, preds = stage_ladder(spec, row.Region, row.Traffic,
                                         tau=a.tau, device=a.device, seed=sd,
                                         stages=stages)
                path = os.path.join(sub, f"preds_seed{sd}.npz")
                np.savez(path,
                         dataset=np.array(key), region=np.array(str(row.Region)),
                         traffic=np.array(str(row.Traffic)), seed=np.array(sd),
                         **preds)
                df["Region"] = row.Region
                df["Traffic"] = row.Traffic
                rows.append(df)
                index.append(dict(dataset=key, region=str(row.Region),
                                  traffic=str(row.Traffic), seed=sd,
                                  path=os.path.relpath(path, a.out),
                                  n_targets=int(np.sum(preds["valid"])),
                                  n_shock=int(np.sum(
                                      np.asarray(preds["valid"], bool)
                                      & np.asarray(preds["shock"], bool)))))

    if not rows:
        raise SystemExit("no series evaluated")

    pd.concat(rows, ignore_index=True).to_csv(
        os.path.join(a.out, "raw_perseed.csv"), index=False)
    idx = pd.DataFrame(index)
    idx.to_csv(os.path.join(a.out, "dump_index.csv"), index=False)
    with open(os.path.join(a.out, "config.json"), "w") as fh:
        json.dump(dict(stages=list(stages), seeds=a.seeds, tau=a.tau,
                       min_shocks=a.min_shocks, datasets=list(keys)), fh,
                  indent=2)

    n_series = idx.groupby(["dataset", "region", "traffic"]).ngroups
    print(f"\nwrote {len(idx)} dumps for {n_series} series "
          f"({a.seeds} seed(s) each) under {a.out}/dumps/")
    print(idx.groupby("dataset")[["n_targets", "n_shock"]].sum().to_string())
    print("\nnext: python tools/analyze_block_bootstrap.py "
          f"--dumps {a.out}")


if __name__ == "__main__":
    main()
