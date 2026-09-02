"""
One command that produces every table and figure of the extended study.

Runs, in order:

  0. dataset profiling            -> the benchmark description table, the
                                     shock-target screening at four thresholds,
                                     and the interpolated-artifact counts
  1. cross-dataset study          -> Delta-vs-original by dataset, the S1..S6
                                     ladder by dataset, the replication table
                                     and the headroom analysis
  2. cross-series study           -> per-series replication across every
                                     evaluable series, and the heterogeneity
                                     regression
  3. shock-threshold sensitivity  -> whether the shock-specific conclusions
                                     survive tau in {1.5, 2.0, 2.5, 3.0}
  4. decision-oriented evaluation -> asymmetric cost, PAM/EPR and the
                                     surge/drop decomposition, per dataset
  5. multi-horizon study          -> whether the conditional Delta-series
                                     result, the headroom rule and the
                                     shock-loss trade-off survive H > 1
  6. uncertainty calibration      -> whether the predicted sigma of stage S5
                                     tracks realized difficulty and how far
                                     the predictive interval is from its
                                     nominal coverage
  7. figures                      -> E1..E7

Stages 4 and 6 are post-hoc on stage 1's prediction dumps, so they cost
nothing extra; stages 1-3 and 5 are where the compute goes.

Analyses that are NOT part of the manuscript live in ``supplementary/`` and are
run separately; nothing in this driver depends on them. ``--preset`` picks a sensible budget:

    smoke    minutes      1 dataset, 1 seed, 2 thresholds -- does it run?
    quick    ~1 hour      full benchmark, 3 seeds, reduced series cap
    full     hours        the configuration the manuscript reports

The public benchmarks must exist first:

    python tools/build_public_datasets.py --source all --freq hourly

Usage:
    python run_extension_pipeline.py --preset full --out results/ext
"""
import argparse
import os
import subprocess
import sys
import time

PRESETS = {
    "smoke": dict(datasets="kospo_daily", seeds="0", cs_seeds="0",
                  taus="1.5,3.0", min_shocks=5, max_series=3,
                  horizons="1,6", h_seeds="0", h_cs_seeds="0"),
    "quick": dict(datasets="default", seeds="0,1,2", cs_seeds="0,1,2",
                  taus="1.5,2.0,2.5,3.0", min_shocks=10, max_series=12,
                  horizons="1,6,24", h_seeds="0,1,2", h_cs_seeds="0"),
    "full": dict(datasets="default", seeds="0,1,2,3,4,5,6,7,8,9",
                 cs_seeds="0,1,2,3,4", taus="1.5,2.0,2.5,3.0",
                 min_shocks=10, max_series=0,
                 horizons="1,6,24", h_seeds="0,1,2,3,4", h_cs_seeds="0,1,2"),
}


def sh(cmd, title, allow_fail=False):
    print("\n" + "#" * 78)
    print(f"#  {title}")
    print("#  $ " + " ".join(cmd))
    print("#" * 78, flush=True)
    t0 = time.time()
    r = subprocess.run(cmd)
    dt = time.time() - t0
    if r.returncode != 0:
        print(f"\n!! FAILED after {dt / 60:.1f} min: {title}")
        if not allow_fail:
            sys.exit(r.returncode)
    else:
        print(f"\n-- done in {dt / 60:.1f} min: {title}", flush=True)
    return dt


def make_figures(out):
    """Draw the extension figures from whatever artifacts exist."""
    import pandas as pd

    from src import figures_ext as F

    figdir = os.path.join(out, "figures")
    os.makedirs(figdir, exist_ok=True)
    made = []

    def read(*parts):
        p = os.path.join(out, *parts)
        return pd.read_csv(p) if os.path.exists(p) else None

    eff = read("crossseries", "per_series_effects.csv")
    if eff is not None and len(eff):
        made.append(F.fig_e1_headroom(figdir, eff))
        made.append(F.fig_e5_gain_distribution(figdir, eff))

    meta = read("crossdataset", "paper_ext_table_replication.csv")
    if meta is not None and len(meta):
        for metric in ("Shock MAE", "MAE"):
            p = F.fig_e2_component_replication(figdir, meta, metric)
            if p:
                made.append(p)

    prof = read("profile", "dataset_summary.csv")
    if prof is not None and len(prof):
        p = F.fig_e3_resolution(figdir, prof)
        if p:
            made.append(p)

    tau = read("tau", "tau_component_effects.csv")
    if tau is not None and len(tau):
        p = F.fig_e4_tau(figdir, tau)
        if p:
            made.append(p)

    hz = read("horizon", "horizon_per_series_effects.csv")
    if hz is not None and len(hz):
        p = F.fig_e6_horizon(figdir, hz)
        if p:
            made.append(p)

    cur = read("calibration", "calibration_curve.csv")
    if cur is not None and len(cur):
        p = F.fig_e7_calibration(figdir, cur,
                                 read("calibration",
                                      "paper_ext_table_calibration.csv"))
        if p:
            made.append(p)

    pro = read("prospective", "prospective_per_series.csv")
    if pro is not None and len(pro):
        p = F.fig_e8_prospective_headroom(figdir, pro)
        if p:
            made.append(p)

    made = [m for m in made if m]
    for m in made:
        print("  figure ->", m)
    if not made:
        print("  no figures drawn: no upstream artifacts found")
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="quick", choices=sorted(PRESETS))
    ap.add_argument("--out", default="results/ext")
    ap.add_argument("--skip", default="",
                    help="comma-separated: profile,crossdataset,crossseries,"
                         "tau,operational,horizon,calibration,figures")
    ap.add_argument("--datasets", default="", help="override the preset")
    ap.add_argument("--seeds", default="", help="override the preset")
    args = ap.parse_args()

    cfg = dict(PRESETS[args.preset])
    if args.datasets:
        cfg["datasets"] = args.datasets
    if args.seeds:
        cfg["seeds"] = cfg["cs_seeds"] = args.seeds
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    os.makedirs(args.out, exist_ok=True)
    py = sys.executable
    print(f"preset={args.preset}  config={cfg}\noutput root: {args.out}")

    timings = {}
    if "profile" not in skip:
        timings["profile"] = sh(
            [py, "tools/dataset_profile.py", "--out",
             os.path.join(args.out, "profile")],
            "0/7  dataset profiling and shock-target screening")

    if "crossdataset" not in skip:
        timings["crossdataset"] = sh(
            [py, "run_crossdataset.py", "--datasets", cfg["datasets"],
             "--seeds", cfg["seeds"], "--blocks", "arch,ladder",
             "--out", os.path.join(args.out, "crossdataset")],
            "1/7  cross-dataset: Delta-series effect and the S1..S6 ladder")

    if "crossseries" not in skip:
        cmd = [py, "run_crossseries.py", "--datasets", cfg["datasets"],
               "--seeds", cfg["cs_seeds"], "--min-shocks", str(cfg["min_shocks"]),
               "--out", os.path.join(args.out, "crossseries")]
        if cfg["max_series"]:
            cmd += ["--max-series", str(cfg["max_series"])]
        timings["crossseries"] = sh(
            cmd, "2/7  cross-series replication and heterogeneity")

    if "tau" not in skip:
        timings["tau"] = sh(
            [py, "run_tau_sensitivity.py", "--datasets", cfg["datasets"],
             "--taus", cfg["taus"], "--seeds", cfg["cs_seeds"],
             "--out", os.path.join(args.out, "tau")],
            "3/7  shock-threshold sensitivity")

    if "operational" not in skip:
        timings["operational"] = sh(
            [py, "run_operational_ext.py",
             "--pred-root", os.path.join(args.out, "crossdataset"),
             "--out", os.path.join(args.out, "operational")],
            "4/7  decision-oriented evaluation across datasets",
            allow_fail=True)

    if "horizon" not in skip:
        cmd = [py, "run_horizon.py", "--datasets", cfg["datasets"],
               "--horizons", cfg["horizons"], "--seeds", cfg["h_seeds"],
               "--cs-seeds", cfg["h_cs_seeds"],
               "--min-shocks", str(cfg["min_shocks"]),
               "--out", os.path.join(args.out, "horizon")]
        if cfg["max_series"]:
            cmd += ["--max-series", str(cfg["max_series"])]
        timings["horizon"] = sh(cmd, "5/7  multi-horizon evaluation")

    if "calibration" not in skip:
        timings["calibration"] = sh(
            [py, "run_uncertainty_calibration.py",
             "--pred-root", os.path.join(args.out, "crossdataset"),
             "--out", os.path.join(args.out, "calibration")],
            "6/7  uncertainty calibration of the heteroscedastic stage",
            allow_fail=True)

    if "figures" not in skip:
        print("\n" + "#" * 78)
        print("#  7/7  figures")
        print("#" * 78, flush=True)
        t0 = time.time()
        make_figures(args.out)
        timings["figures"] = time.time() - t0

    print("\n" + "=" * 78)
    print("  WALL CLOCK")
    print("=" * 78)
    for k, v in timings.items():
        print(f"  {k:14s} {v / 60:8.1f} min")
    print(f"  {'TOTAL':14s} {sum(timings.values()) / 60:8.1f} min")
    print(f"\nAll artifacts under {args.out}")


if __name__ == "__main__":
    main()
