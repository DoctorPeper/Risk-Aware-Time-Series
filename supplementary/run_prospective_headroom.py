"""
Prospectively defined headroom (extension, Study 7).

The heterogeneity result of Study 2 is that the Delta-series representation
helps where the original-series model has *headroom* -- where it is far from,
or worse than, a no-change forecast. As reported there, headroom and benefit
are both built from the level model's TEST error:

    H_i      = MAE^test_{i,level} / E^test_{i,naive}
    B_i      = (MAE^test_{i,level} - MAE^test_{i,Delta}) / MAE^test_{i,level}

The two quantities share MAE^test_{i,level}. A sceptical reader is right to
ask how much of the association between them that alone produces: sampling
noise in the shared term moves H and B together even if the underlying
relationship were absent, so part of the correlation is mechanical rather than
substantive. The manuscript already says so and declines to read the
association causally. This study removes the objection instead of conceding it.

The construction is simple. The level model is scored a second time on the
HELD-OUT monitoring slice -- the final 20% of the development period, which is
excluded from fitting, from the standardization constants and from every
gradient update -- against the no-change error on exactly those targets:

    H^val_i  = MAE^val_{i,level} / E^val_{i,naive}

``H^val`` is then correlated with the unchanged test-period benefit ``B_i``.
Predictor and outcome now share no observation whatsoever: one is computed on
the development period, the other on the test period, and no term appears in
both. If the headroom relationship is an artifact of the shared baseline it
should collapse here; if it survives, the shared-baseline objection is
answered with a measurement rather than a caveat.

Three further quantities come out of the same run at no extra cost:

* ``rho(H^val, H^test)`` -- how faithfully the development-period proxy tracks
  the retrospective quantity the manuscript actually reports;
* ``rho(B^val, B^test)`` -- whether the benefit itself is stable from the
  development period to the test period, which is the fully prospective
  version of the question;
* a decision rule. ``H^val > 1`` says "on data available before deployment,
  the level model is already worse than persistence". Applying that rule as a
  screen and reporting how the selected and rejected series actually behave on
  the test period turns the correlation into the operational statement a
  network operator would use: not "headroom explains variance" but "this test,
  run in advance, picks the series where differencing pays".

Nothing about the training protocol changes. ``stage_ladder`` is called with
the same stages, seeds and screen as ``run_crossseries.py`` and with
``score_val=True``, which adds one eval-mode forward pass per fitted model and
consumes no randomness. The test-period numbers this script produces must
therefore equal those in ``crossseries/per_series_effects.csv`` to the last
digit; ``--reference`` checks exactly that and prints the largest discrepancy,
so a silent protocol drift cannot hide behind a new table.

Usage:
    python run_prospective_headroom.py --datasets default --seeds 0,1,2,3,4 \
        --min-shocks 10 --out results/ext_full/prospective \
        --reference results/ext_full/crossseries/per_series_effects.csv
"""
import os
import sys

# This file sits one level below the repository root, so the ``src``
# package is not importable when it is run directly. Adding the root
# here keeps the invocation identical to the paper's entry points
# (``python supplementary/<script>.py`` from the repository root)
# rather than requiring PYTHONPATH to be set by hand.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

STAGES = ("S1", "S2")

# Both headroom variants, so every table can be read against the quantity the
# manuscript currently reports rather than only against itself.
H_VAL = "Val headroom (MASE-1)"
H_TEST = "S1 headroom (MASE-1)"
B_TEST = "Delta gain (%)"
B_VAL = "Val Delta gain (%)"


# --------------------------------------------------------------------- fitting
def collect(datasets, seeds, tau, device, out, min_shocks, max_series=None):
    from src.datasets import resolve, screen_series
    from src.pipeline import stage_ladder

    per_seed = []
    for key in datasets:
        spec = resolve(key)
        if not os.path.exists(spec.path):
            print(f"[{key}] SKIP - {spec.path} not found")
            continue
        # identical screen to run_crossseries, so the series set is the same
        # one the reported per-series analysis uses
        scr = screen_series(spec, tau=tau, min_test_shocks=min_shocks)
        inc = scr[scr["Included"]]
        if max_series:
            inc = inc.head(max_series)
        print(f"\n[{key}] {len(inc)}/{len(scr)} series pass the "
              f">={min_shocks}-shock screen")
        for i, row in enumerate(inc.itertuples(), 1):
            t0 = time.time()
            for seed in seeds:
                df, _ = stage_ladder(spec, row.Region, row.Traffic, tau=tau,
                                     device=device, seed=seed, stages=STAGES,
                                     score_val=True)
                per_seed.append(df)
            print(f"  [{i}/{len(inc)}] {row.Region}/{row.Traffic} "
                  f"n_shock={row.TestShocks}  ({time.time() - t0:.0f}s)")
    if not per_seed:
        raise SystemExit("no series evaluated")
    raw = pd.concat(per_seed, ignore_index=True)
    raw.to_csv(os.path.join(out, "raw_prospective_perseed.csv"), index=False)
    return raw


# -------------------------------------------------------------------- reduction
def per_series(raw, tau, out):
    """Average over seeds within a series, then form both headrooms and both
    benefits.

    Seed averaging happens before the contrast, exactly as in
    ``run_crossseries.per_series_effects``: a per-seed ratio averaged afterwards
    is a different estimator, and mixing the two across tables is how two
    numbers that should agree stop agreeing.
    """
    from src.heterogeneity import describe_series

    keys = ["dataset", "label", "Region", "Traffic", "Window", "Stage"]
    vals = [c for c in ("MAE", "MASE-1", "Shock MAE", "N", "Shock N",
                        "Val MAE", "Val MASE-1", "Val Shock MAE", "Val N",
                        "Val Shock N", "Val naive MAE", "stop_epoch")
            if c in raw.columns]
    m = raw.groupby(keys, sort=False)[vals].mean().reset_index()
    piv = m.pivot_table(index=["dataset", "label", "Region", "Traffic", "Window"],
                        columns="Stage", values=vals)
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv = piv.reset_index()

    piv[B_TEST] = (piv["MAE_S1"] - piv["MAE_S2"]) / piv["MAE_S1"] * 100
    piv[B_VAL] = (piv["Val MAE_S1"] - piv["Val MAE_S2"]) / piv["Val MAE_S1"] * 100
    piv[H_TEST] = piv["MASE-1_S1"]
    piv[H_VAL] = piv["Val MASE-1_S1"]

    desc = pd.DataFrame([describe_series(r.dataset, r.Region, r.Traffic, tau=tau,
                                         W=int(r.Window))
                         for r in piv.itertuples()])
    drop = [c for c in desc.columns
            if c in piv.columns and c not in ("dataset", "Region", "Traffic")]
    desc = desc.drop(columns=drop)
    eff = piv.merge(desc, on=["dataset", "Region", "Traffic"], how="left")
    eff.to_csv(os.path.join(out, "prospective_per_series.csv"), index=False)
    return eff


def reproduction_check(eff, reference, out):
    """Does the re-run reproduce the reported test-period numbers exactly?

    ``score_val=True`` adds forward passes and nothing else, so the answer must
    be yes to floating-point noise. If it is not, either the protocol drifted
    or training is not deterministic on this machine, and every comparison
    below would be between two different experiments.
    """
    if not reference or not os.path.exists(reference):
        print(f"\n[reproduction] no reference at {reference} - skipped")
        return None
    ref = pd.read_csv(reference)
    on = ["dataset", "Region", "Traffic", "Window"]
    cols = [c for c in ("MAE_S1", "MAE_S2", "MASE-1_S1", B_TEST) if c in ref.columns]
    j = eff[on + cols].merge(ref[on + cols], on=on, suffixes=("_new", "_ref"))
    rows = []
    for c in cols:
        a, b = j[f"{c}_new"].values, j[f"{c}_ref"].values
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.abs(a - b) / np.where(np.abs(b) > 0, np.abs(b), np.nan)
        rows.append(dict(quantity=c, n_series=len(j),
                         max_abs_diff=float(np.nanmax(np.abs(a - b))),
                         max_rel_diff=float(np.nanmax(rel)),
                         exact_matches=int((a == b).sum())))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(out, "prospective_reproduction_check.csv"), index=False)
    print("\n" + "=" * 78)
    print(f"  REPRODUCTION CHECK vs {reference}")
    print("=" * 78)
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.6g}"))
    worst = float(tab["max_rel_diff"].max())
    print(f"\n  largest relative disagreement: {worst:.2e} "
          f"({'deterministic re-run confirmed' if worst < 1e-9 else 'NOT bit-identical - investigate before quoting anything below'})")
    return tab


# --------------------------------------------------------------------- analysis
def correlations(eff, out):
    """Every pairing, pooled / demeaned / per dataset, in one table.

    The demeaned (within-dataset) column is the one that matters. Four datasets
    lying on a line produce a large pooled correlation with an effective sample
    size of four; subtracting each dataset's mean from both variables removes
    every between-dataset difference and asks the question of series that share
    a source, a resolution and a measurement pipeline.
    """
    from src.heterogeneity import per_dataset_spearman, within_dataset_pooled

    pairs = [
        (H_VAL, B_TEST,
         "development-period headroom -> test-period Delta benefit  [INDEPENDENT]"),
        (H_TEST, B_TEST,
         "test-period headroom -> test-period Delta benefit  [shared baseline]"),
        (H_VAL, H_TEST, "development-period headroom -> test-period headroom"),
        (B_VAL, B_TEST, "development-period benefit -> test-period benefit"),
    ]
    rows, per_ds = [], []
    for x, y, name in pairs:
        if x not in eff.columns or y not in eff.columns:
            continue
        r = within_dataset_pooled(eff, y, x)
        if "within_rho" not in r:
            continue
        rows.append(dict(pairing=name, predictor=x, outcome=y, **{
            k: r[k] for k in ("n_series", "n_groups", "pooled_rho", "pooled_p",
                              "within_rho", "within_p", "between_rho")}))
        d = per_dataset_spearman(eff, y, x)
        d.insert(0, "pairing", name)
        per_ds.append(d)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(out, "prospective_correlations.csv"), index=False)
    if per_ds:
        pd.concat(per_ds, ignore_index=True).to_csv(
            os.path.join(out, "prospective_correlations_by_dataset.csv"),
            index=False)
    return tab, (pd.concat(per_ds, ignore_index=True) if per_ds else pd.DataFrame())


def regression(eff, out):
    """The pre-specified two-descriptor model, with the prospective headroom
    substituted for the retrospective one.

    Same form as the Study 2 regression, so the coefficient on headroom is
    directly comparable: the question is whether it keeps its sign, its size
    and its significance once the predictor can no longer borrow the outcome's
    baseline.
    """
    from src.heterogeneity import gain_regression

    made = {}
    for tag, desc in (("prospective", [H_VAL, "Lag1 AC (level)"]),
                      ("retrospective", [H_TEST, "Lag1 AC (level)"])):
        tab, info = gain_regression(eff, B_TEST, descriptors=desc)
        if len(tab):
            tab.to_csv(os.path.join(out, f"prospective_regression_{tag}.csv"),
                       index=False)
            with open(os.path.join(out, f"prospective_regression_{tag}.json"),
                      "w") as f:
                json.dump({k: (None if isinstance(v, float) and np.isnan(v) else v)
                           for k, v in info.items()}, f, indent=2)
        made[tag] = (tab, info)
    return made


def decision_rule(eff, out, thresholds=(0.8, 0.9, 1.0, 1.1, 1.25)):
    """Screen on development data, then look at what the test period did.

    A correlation says the association exists. This says what an operator would
    have got by acting on it: apply "use the Delta-series representation on
    series whose level model is already at least this far from persistence
    before deployment", and report the realized test-period benefit of the
    series the rule selects against the series it rejects. Precision is the
    number that matters operationally -- of the series the rule sends to the
    Delta-series model, how many actually improved -- and the gap in mean
    benefit is what the screen is worth.
    """
    from scipy.stats import mannwhitneyu

    d = eff[[H_VAL, B_TEST, "dataset"]].dropna()
    y = (d[B_TEST] > 0).values
    rows = []
    for t in thresholds:
        sel = (d[H_VAL] > t).values
        tp = int((sel & y).sum()); fp = int((sel & ~y).sum())
        fn = int((~sel & y).sum()); tn = int((~sel & ~y).sum())
        g_in = d[B_TEST].values[sel]; g_out = d[B_TEST].values[~sel]
        try:
            mw = float(mannwhitneyu(g_in, g_out, alternative="greater").pvalue) \
                if len(g_in) and len(g_out) else float("nan")
        except ValueError:
            mw = float("nan")
        rows.append({
            "H_val threshold": t, "selected": int(sel.sum()),
            "rejected": int((~sel).sum()),
            "precision (selected that improved)":
                float(tp / (tp + fp)) if tp + fp else float("nan"),
            "recall (improvers selected)":
                float(tp / (tp + fn)) if tp + fn else float("nan"),
            "accuracy": float((tp + tn) / len(d)),
            "base rate (all series improve)": float(y.mean()),
            "mean gain | selected (%)":
                float(np.mean(g_in)) if len(g_in) else float("nan"),
            "mean gain | rejected (%)":
                float(np.mean(g_out)) if len(g_out) else float("nan"),
            "median gain | selected (%)":
                float(np.median(g_in)) if len(g_in) else float("nan"),
            "median gain | rejected (%)":
                float(np.median(g_out)) if len(g_out) else float("nan"),
            "Mann-Whitney p (selected > rejected)": mw,
        })
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(out, "prospective_decision_rule.csv"), index=False)
    return tab


# ------------------------------------------------------------------------ main
def analyse(eff, out, reference):
    pd.set_option("display.width", 220)
    fmt = lambda v: f"{v:.4g}"

    reproduction_check(eff, reference, out)

    tab, by_ds = correlations(eff, out)
    print("\n" + "=" * 78)
    print("  HEADROOM ASSOCIATION WITH AND WITHOUT A SHARED BASELINE")
    print("=" * 78)
    print(tab.drop(columns=["predictor", "outcome"]).to_string(index=False,
                                                              float_format=fmt))
    print("\n  The first row shares no observation between predictor and "
          "outcome.\n  The second is the quantity the manuscript reports; the "
          "gap between\n  them is the part of the reported association that the "
          "shared level-model\n  error could account for.")
    if len(by_ds):
        print("\n-- within each dataset --")
        print(by_ds.to_string(index=False, float_format=fmt))

    made = regression(eff, out)
    for tag, (rtab, info) in made.items():
        if len(rtab):
            print(f"\n-- two-descriptor OLS, {tag} headroom "
                  f"(n={info['n']}, R2={info['R2']:.3f}) --")
            print(rtab.to_string(index=False, float_format=fmt))

    dec = decision_rule(eff, out)
    print("\n" + "=" * 78)
    print("  SCREENING IN ADVANCE: apply the rule on development data only")
    print("=" * 78)
    print(dec.to_string(index=False, float_format=fmt))
    print("\n  'precision' is the share of series the rule sends to the "
          "Delta-series\n  model that actually improved on the test period; "
          "compare it with the\n  base rate in the column beside it.")
    return tab, dec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="default")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--min-shocks", type=int, default=10)
    ap.add_argument("--max-series", type=int, default=0)
    ap.add_argument("--out", default="results/prospective")
    ap.add_argument("--reference", default="",
                    help="per_series_effects.csv of the reported cross-series "
                         "run; the test-period numbers must reproduce exactly")
    ap.add_argument("--reaggregate", action="store_true",
                    help="recompute every table from the stored per-seed frame "
                         "without training anything")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    raw_path = os.path.join(args.out, "raw_prospective_perseed.csv")

    if args.reaggregate:
        if not os.path.exists(raw_path):
            raise SystemExit(f"--reaggregate needs {raw_path}")
        raw = pd.read_csv(raw_path)
        print(f"reaggregating {len(raw)} rows from {raw_path}")
    else:
        from src.datasets import expand
        from src.train_utils import get_device
        datasets = expand(args.datasets)
        seeds = [int(s) for s in args.seeds.split(",")]
        device = get_device()
        print(f"Device: {device} | datasets={datasets} | seeds={seeds} "
              f"| min_shocks={args.min_shocks}")
        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump(dict(datasets=datasets, seeds=seeds, tau=args.tau,
                           min_shocks=args.min_shocks, stages=list(STAGES),
                           max_series=args.max_series or None), f, indent=2)
        raw = collect(datasets, seeds, args.tau, device, args.out,
                      args.min_shocks, args.max_series or None)

    eff = per_series(raw, args.tau, args.out)
    analyse(eff, args.out, args.reference)
    print(f"\nDone. Artifacts in {args.out}")


if __name__ == "__main__":
    main()
