> **Development note, not part of the paper.** This file is a working document kept
> from the development of the study. It is not maintained against the manuscript,
> and file paths in it refer to the development repository rather than to this one.
> See [`../README.md`](../README.md) for what this repository contains.

# Extension: from one dataset to a four-dataset robustness study

This document covers **only the extension**. `README.md` still describes the v1
study, and every v1 script reproduces its original numbers unchanged.

The extension keeps the method fixed and changes what it is asked to survive.
Nothing in the framework was tuned, re-parameterized, or added; the split
protocol, the shock-labelling rule, the epoch budgets, and the risk-parameter
selection routine are the v1 ones, imported rather than reimplemented
(`src/risk.py` is now the single definition, and `run_experiments.py` imports
from it). What is new is the benchmark, the evaluation hygiene the benchmark
forces, and three analyses v1 could not run.

---

## 1. What the extension adds

| | v1 | extension |
|---|---|---|
| Datasets | 1 (enterprise backbone) | 4 sources, 7 registered benchmarks |
| Series evaluated | 12 links, one network | up to 109 series across four networks |
| Shock-labelled test targets | 170 | ~3,100 |
| Sampling resolutions | daily | daily **and** hourly, compared directly |
| Forecast horizon | 1 step | direct H-step at H ∈ {1, 6, 24} |
| Shock threshold | fixed at τ = 2.0 | swept over {1.5, 2.0, 2.5, 3.0} |
| Cross-dataset metric | none (MAE only) | MASE-1, MASE-seasonal, sMAPE, nMAE |
| Measurement artifacts | not addressed | detected, interpolated, and excluded from scoring |
| Result framing | pooled means | replication counts + sign tests + per-series heterogeneity model |

Five studies, each answering one open question from the v1 discussion:

- **Study 1 — cross-dataset** (`run_crossdataset.py`). Does the Δ-series result
  and the S1–S6 ladder replicate on new networks?
- **Study 2 — cross-series and heterogeneity** (`run_crossseries.py`). On how
  many individual series does each component actually help, and what property
  of a series predicts that? This is the study that reconciles the v1 headline
  with the weaker public-dataset results.
- **Study 3 — threshold sensitivity** (`run_tau_sensitivity.py`). v1 names this
  as an explicit limitation. τ enters the evaluation subset *and* the training
  labels, so the sweep re-runs the method rather than re-reporting it.
- **Study 4 — decision-oriented evaluation** (`run_operational_ext.py`). Does
  the "cheaper globally, more expensive on shocks" finding replicate? Post-hoc
  on Study 1's dumps, so it is free.
- **Study 5 — multi-horizon** (`run_horizon.py`). One step ahead is the setting
  most favourable to a representation that predicts change. Does the
  conditional Δ-series result, the headroom rule that predicts it, and the
  shock-loss trade-off survive at H = 6 and H = 24? The task is **direct**
  H-step (one model per horizon, input window ending H steps before the
  target), the Δ-series target becomes the H-step change `x_t − x_{t−H}`, and
  the MASE-1 denominator becomes the H-step naive forecast — all three
  generalize together, so headroom keeps its meaning at every horizon.
  `tools/check_horizon_equivalence.py` asserts array-by-array that H = 1
  reduces exactly to the one-step construction used in Studies 1–4.

---

## 2. The benchmark

Every benchmark is declared in one place, `src/datasets.py`. Adding a dataset
is a registry entry, never an edit to an experiment script.

| key | source | series | obs/series | shock rate (τ=2) | test shocks | shock-evaluable |
|---|---|---:|---:|---:|---:|:--:|
| `kospo_daily` | enterprise backbone (v1) | 14 | 757 | 6.11% | 173 | yes |
| `abilene_hourly` | Abilene / Internet2 | 12 | 4,032 | 3.79% | 444 | yes |
| `geant_hourly` | GÉANT (TOTEM) | 23 | 2,698 | 3.48% | 284 | yes |
| `cesnet_hourly` | CESNET-TimeSeries24 | 60 | 6,717 | 4.49% | 2,242 | yes |
| `abilene_daily` | same as above | 12 | 168 | 5.59% | 18 | **no** |
| `geant_daily` | same as above | 23 | 116 | 3.21% | 2 | **no** |
| `cesnet_daily` | same as above | 60 | 280 | 4.55% | 88 | **no** |

`DEFAULT_SUITE` is the four shock-evaluable benchmarks; `DAILY_SUITE` is the
daily set, used only for the resolution comparison.

### Why hourly, and why the daily sets are kept anyway

Aggregated to one day, Abilene has 168 observations per node and GÉANT has 116.
After the chronological 80/20 split that leaves 32 and 22 test windows, and at
τ = 2 **no** GÉANT series and **one** Abilene series carries five shock-labelled
test targets. A shock-only analysis on those sets is not possible — which is
itself the finding that motivates the hourly benchmark, so the daily sets are
kept and reported rather than dropped. `tools/build_public_datasets.py` rebuilds
the hourly series from the raw archives already in `dataset/`.

### Provenance of the rebuilt series

The builder is verifiable against what the repository already shipped:

```
python tools/build_public_datasets.py --source abilene --freq daily --verify --include-self
  -> 2016 matched rows, max relative deviation 0.000e+00

python tools/build_public_datasets.py --source geant --freq daily --verify
  -> 2668 matched rows, max relative deviation 5.061e-16
```

Those two commands use different flags because the two shipped CSVs were built
under different conventions: the Abilene one **includes** traffic a node sends
to itself, the GÉANT one **excludes** it. The builder's default excludes it for
both, since intra-node traffic never traverses a backbone link and is therefore
not the quantity a capacity planner forecasts. It is 3–29% of a node's total in
Abilene, so the choice is not cosmetic — hence the flag, and hence the exact
reproduction of both conventions.

### Measurement artifacts

GÉANT contains two sampling intervals — 2005-01-24 02:00 and 2005-02-23 21:00 —
whose recorded volume exceeds the series median by four to five orders of
magnitude on 13 and 12 of the 23 PoPs simultaneously. Thirteen backbone links
do not surge by a factor of 25 in the same hour; one corrupted traffic-matrix
file does.

Left in place they were not a cosmetic problem. They inflated σ_Δ so severely
that τ·σ_Δ exceeded every genuine excursion, and **GÉANT reported zero
shock-labelled test targets at every threshold** — the artifacts erased exactly
the events the study is about. Lag-1 autocorrelation of the level read 0.004,
i.e. the series looked like white noise.

Two rules, both stated in `src/datasets.py`:

- **network-level**: an interval is condemned for every series when ≥25% of the
  series exceed 25× their own median in it. The criterion is *simultaneity*, not
  magnitude, which makes it a statement about the measurement rather than about
  traffic.
- **per-series**: a non-positive value is a gap; a value above 100× the series
  median is not physically realizable on a fixed-capacity link.

Neither rule cuts from below — a collapse to a fraction of the median is
precisely the downward shock the framework forecasts. The rules flag **nothing
at all** in KOSPO and in daily Abilene, and 0.03–0.19% elsewhere. Flagged points
are linearly interpolated so the grid stays uniform, and the mask is carried
through to scoring: any target whose value *or input window* touches an
interpolated point is excluded from every metric. After cleaning, GÉANT hourly
reads lag-1 AC 0.933, shock rate 3.48%, and 284 evaluable shock targets.

### Series selection

Fixed by one rule applied to every dataset: **the highest-volume series among
those carrying at least ten shock-labelled test targets**. Volume alone picks a
GÉANT PoP with a single evaluable shock; shock count alone would pick the series
where a shock-aware method has the most room to look good. Screening on a count
and ranking on volume keeps the choice independent of any model output.
`src/datasets.py` hard-codes the result and `verify_primary()` re-derives it, so
the value is auditable rather than trusted:

```
python -c "import sys;sys.path.insert(0,'.');from src.datasets import _selfcheck;_selfcheck()"
```

On KOSPO the rule returns `Jinju/Input` — the v1 primary series, unchanged.

---

## 3. Running it

```bash
# 0. build the public benchmarks (once; ~5 min, CPU only)
python tools/build_public_datasets.py --source all --freq hourly --cesnet-top 60

# 1. everything
python run_extension_pipeline.py --preset full --out results/ext
```

Or with Docker:

```bash
docker compose run --rm builddata     # once
docker compose run --rm extall        # the full study
docker compose run --rm extquick      # reduced budget
```

Presets:

| preset | datasets | seeds | series cap | rough cost |
|---|---|---|---|---|
| `smoke` | KOSPO only | 1 | 3 | minutes — does it run? |
| `quick` | all four | 3 | 12/dataset | ~1 h on an RTX 5070 Ti |
| `full` | all four | 10 (5 for cross-series) | none | several hours |

Individual studies:

```bash
python run_crossdataset.py    --datasets default --seeds 0,1,2,3,4,5,6,7,8,9
python run_crossseries.py     --datasets default --seeds 0,1,2,3,4 --min-shocks 10
python run_tau_sensitivity.py --datasets default --taus 1.5,2.0,2.5,3.0
python run_operational_ext.py --pred-root results/ext/crossdataset
python run_horizon.py         --datasets default --horizons 1,6,24 \
                              --seeds 0,1,2,3,4 --cs-seeds 0,1,2
```

`run_crossdataset.py` and `run_horizon.py` both accept `--reaggregate`, which
rebuilds every summary table from the raw per-seed CSVs without training
anything (and without needing a GPU stack installed). Use it after changing an
aggregation rule instead of re-running the experiments.

Check the horizon refactor before trusting it:

```bash
python tools/check_horizon_equivalence.py     # must print MISMATCHES: 0
python tools/audit_numbers.py --results results/ext_full   # 94/94 checks
```

The second one re-derives every load-bearing number in the manuscript from the
result files and fails loudly if the text and the artifacts disagree.

Start with `--preset smoke` on the target machine. It exercises every code path
in a few minutes and will surface a missing dataset or a CUDA mismatch before a
multi-hour run does.

---

## 4. Output map

Files prefixed `paper_ext_table_*` are the ones the manuscript quotes.

```
results/ext/
  profile/
    dataset_summary.csv                        benchmark description table
    series_profile.csv                         per-series descriptive statistics
    threshold_screening.csv                    evaluable series at each tau
  crossdataset/
    paper_ext_table_delta_by_dataset.csv       Delta-vs-original, per dataset
    table_delta_effect_by_model.csv            ... broken out by architecture
    paper_ext_table_ladder.csv                 S1..S6, per dataset, mean +/- std
    paper_ext_table_replication.csv            does each component replicate?
    paper_ext_table_headroom.csv               gain vs original-series headroom
    table_ladder_paired_tests.csv              paired Wilcoxon / permutation
    <dataset>/preds_seed*.npz                  prediction dumps (feed Study 4)
    <dataset>/series_screening.csv             which series were considered
  crossseries/
    per_series_effects.csv                     one row per series: gains + descriptors
    paper_ext_table_crossseries_replication.csv  k/n series improved, sign tests
    heterogeneity_regression_*.csv             OLS on standardized descriptors
    heterogeneity_within_dataset_*.csv         the same association inside each dataset
  tau/
    paper_ext_table_tau_ladder.csv             the ladder at each threshold
    paper_ext_table_tau_stability.csv          is the SIGN of each effect stable?
    tau_shock_counts.csv                       evaluable targets at each threshold
  operational/
    paper_ext_table_cost_by_dataset.csv        asymmetric cost sweep
    paper_ext_table_cost_replication.csv       does the v1 direction replicate?
    paper_ext_table_shock_direction.csv        surge / drop decomposition
  figures/
    figE1_headroom_vs_gain.{png,pdf}
    figE2_component_replication_*.{png,pdf}
    figE3_resolution_shock_availability.{png,pdf}
    figE4_tau_sensitivity_*.{png,pdf}
    figE5_gain_distribution.{png,pdf}
```

---

## 5. How to read the results

**Replication is counted, not averaged.** A component that helps on sixty series
and hurts on twenty is a conditional effect, and its mean hides the condition
worth reporting. Every headline table gives k/n with an exact sign test, and the
pooled mean second.

**Components are measured against the stage before them.** The ladder is
cumulative, so the shock-probability head's own effect is S4 − S3, never S4 − S2.
S3 and S4 push shock-region error in the same direction, so the wrong reference
roughly doubles the head's apparent benefit. This matters: on KOSPO, S4 − S2
shows the head improving shock-only MAE on 12 of 12 series, while S4 − S3 — the
correct contrast — shows 3 of 12 and no significant effect. The second is the
real number, and it is the one that agrees with v1.

**Absolute errors are never compared across datasets.** Traffic volumes differ
by four orders of magnitude. Cross-dataset statements use MASE and relative
reduction; raw MAE appears only within a dataset.

**MASE-1 doubles as a diagnostic.** Its denominator is the in-sample error of a
no-change forecast, which is exactly the Δ_base = 0 baseline the risk rule
shrinks toward. So MASE-1 < 1 means the model beats that baseline, and
MASE-1 > 1 for the original-series model means the level model is worse than
doing nothing — which is the headroom variable of Study 2.

---

## 6. Findings from the CPU pre-run

These come from a reduced run (KOSPO and GÉANT only, 1–2 seeds) used to validate
the pipeline. **They are indicative, not the manuscript numbers** — rerun at the
`full` preset on the GPU before quoting anything.

1. **The Δ-series gain does not replicate as a blanket claim, and its size is
   predictable.** KOSPO's primary series reproduces v1 (MAE 129.9 → 70.0, a 46%
   reduction). GÉANT hourly shows −2.5%: the representation slightly *hurts*.
   Across the twelve KOSPO series the gain improves only 7 of 12, median +0.2%.
   The separating variable is headroom: S1 MASE-1 is 1.58 and 2.07 on the two
   series with ~45% gains, and below 1 on every series where Δ does not help
   (within-dataset Spearman ρ = 0.46). v1's "47–75% reduction" is a property of
   two series, not of the representation.

2. **Adaptive shock-aware learning is the component that does replicate.** On
   shock-only MAE, S3 − S2 improves **12 of 12** KOSPO series (sign test
   p = 0.0005, median +5.1%). This strengthens v1's most carefully hedged claim.

3. **The shock-probability head has no detectable effect on accuracy** once
   measured against S3 (3 of 12 series, p = 0.15) — consistent with v1's own
   conclusion, now on the correct contrast.

4. **The Δ-series representation makes shock-region error worse.** S2 − S1 on
   shock-only MAE degrades 10 of 12 series (p = 0.039, median −5.9%). v1's
   Jinju numbers (334 → 363) showed this on one series; it generalizes.

5. **Risk-conditioned inference reproduces the v1 trade-off on KOSPO**: global
   cost −2.3% to −4.7% as the under-prediction penalty rises 1:1 → 10:1, and
   shock-only cost +5.1% to +7.1%. Whether that direction holds on the public
   datasets needs the full run.

---

## 7. Files added or changed

**New**

```
src/datasets.py            benchmark registry, cleaning rules, series screening
src/metrics.py             MASE / sMAPE / nMAE and the masked evaluator
src/pipeline.py            dataset-aware prep + the S1..S6 ladder
src/heterogeneity.py       pre-training series descriptors + the gain model
src/risk.py                the canonical Eq. 10-11 implementation
src/figures_ext.py         figures E1..E5
run_crossdataset.py        Study 1
run_crossseries.py         Study 2
run_tau_sensitivity.py     Study 3
run_operational_ext.py     Study 4
run_extension_pipeline.py  the orchestrator
tools/build_public_datasets.py   Abilene / GEANT / CESNET builders
tools/dataset_profile.py         benchmark profiling and screening
```

**Changed**

```
run_experiments.py    the Eq. 10-11 helpers now come from src/risk.py; the
                      names are re-exported unchanged, so every v1 call site
                      and every v1 result is untouched
requirements.txt      pandas >= 2.1 (the builder needs future_stack)
docker-compose.yml    builddata / profile / extall / extquick services
```

**Generated into `dataset/`** (all rebuildable, none committed)

```
abilene_hourly_v2.csv  abilene_daily_v2.csv
geant_hourly_v2.csv    geant_daily_v2.csv
cesnet_top60_hourly_v2.csv  cesnet_top60_hourly_selection.csv
```

---

## 8. Housekeeping

`tools/build_public_datasets.py` reads `dataset/abilene_extract/X01..X24`. If
only the `.gz` files are present it reads those directly; if both exist it
prefers the plain file. The uncompressed set is ~480 MB and can be deleted once
the CSVs are built — the builder does not need it again.

`.gitignore` already excludes `*.csv` and `results/`, so none of the generated
benchmarks or artifacts can be committed by accident. Run
`python check_before_push.py` before any push, as for v1.
