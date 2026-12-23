# Release contents

This file is what the paper's availability statement points at. It enumerates,
item by item, what this repository publishes and what it deliberately does not,
with the path of every artifact.

Reviewer 1's point 12 asked for eight specific things: *code, series
identifiers, date ranges, dataset versions, preprocessing masks, exact seed
sets, model configurations, and selection results.* Each has a section below.
Anything named here exists in the repository at the path given; if a path in
this file does not resolve, that is a bug and we would like to hear about it.

Companion documents: [`DATA.md`](DATA.md) explains how the benchmarks are built
and why the enterprise series is withheld; [`README.md`](README.md) explains how
to run the studies and where each number in the paper comes from.

---

## 1. Code

| What | Where |
|---|---|
| Model, training loop, evaluation | `src/` |
| Study runners | `run_*.py` in the repository root |
| Analysis and table/figure generators | `tools/` |
| Pinned environment | `requirements.txt`, `Dockerfile`, `docker-compose.yml` |

Two tools matter most for checking the paper rather than re-running it:

```bash
python tools/audit_numbers.py     # re-derives every number quoted in the text
python tools/make_manifest.py     # regenerates the experiment manifest
```

`audit_numbers.py` reads the committed result files and checks them against the
values printed in the manuscript. It reports **137/137** on the released
artifacts. It needs no GPU, no raw data and no re-training.

## 2. Series identifiers

`results/ext_full/profile/series_profile.csv` — one row per series (204 rows),
keyed by `dataset`, `Region`, `Traffic`, with its length, variability, change
kurtosis, autocorrelation and shock rate at each threshold.

`results/ext_full/profile/threshold_screening.csv` — the screening table the
eligible population and the primary series are read off: which series were
considered, how many evaluable shock targets each carries at each threshold,
and which pass the ten-target criterion.

The eligible population is the 84 series with at least ten evaluable shock
targets in the held-out test period; the primary series of a network is its
highest-volume eligible series.

## 3. Date ranges

`results/ext_full/profile/series_date_ranges.csv` — the first and last
observation of every series, its observation count, and how many of its
observations the contamination rule flagged.

Series lengths are **not uniform within a network**: KOSPO ranges from 633 to
761 observations and CESNET hourly from 6,708 to 6,717, while Abilene and GÉANT
are uniform. Table II of the paper reports the primary series' length, which is
what its "Observations (Primary)" column means. This file is the per-series
ground truth.

| Dataset | Resolution | Series | Period |
|---|---|---|---|
| KOSPO | daily | 14 | 2021-04-20 – 2023-05-20 |
| Abilene | hourly / daily | 12 | 2004-03-01 – 2004-08-15 |
| GÉANT | hourly / daily | 23 | 2005-01-01 – 2005-04-29 |
| CESNET | hourly / daily | 60 | 2020-01-01 – 2020-10-06 |

## 4. Dataset versions

`dataset/CHECKSUMS.sha256` — the SHA-256 of every rebuilt benchmark file and of
`data.csv`. The benchmark CSVs are not committed (they are large and
redistributable from their original releases; see `DATA.md`), so the checksums
are how a reader confirms that a rebuild produced the same bytes the reported
results were computed from:

```bash
python tools/build_public_datasets.py --source all --freq hourly
sha256sum -c dataset/CHECKSUMS.sha256        # data.csv will fail unless you hold it
```

Source archives and their provenance, including the self-traffic and
partial-bin conventions the builder applies, are documented in `DATA.md`. The
reconstruction was verified against the original archives with a maximum
relative deviation of 0 for Abilene and 5.06 × 10⁻¹⁶ for GÉANT.

## 5. Preprocessing masks

`results/ext_full/profile/contamination_mask.csv` — **every timestamp removed
by the contamination rule**, one row per (dataset, series, timestamp), with the
rule that condemned it:

| Dataset | network rule | series rule | total |
|---|---|---|---|
| Abilene hourly | — | 2 | 2 |
| GÉANT daily | 23 | — | 23 |
| GÉANT hourly | 46 | 52 | 98 |
| CESNET hourly | — | 134 | 134 |
| KOSPO, and all daily aggregates not listed | — | — | 0 |

The file carries **timestamps only, never traffic values**, so it is publishable
for the proprietary series as well — KOSPO has no flagged observations in any
case. `tools/export_release_artifacts.py` regenerates it, and its counts
reproduce the per-dataset artifact counts in
`results/ext_full/profile/dataset_summary.csv` exactly.

The rule itself is stated in `DATA.md` and in §IV-A of the paper: a timestamp is
condemned at the **network** level when at least a quarter of the series
simultaneously exceed 25× their own medians, and at the **series** level when a
value is non-positive or exceeds 100× that series' median. It was fixed during
benchmark construction, before any comparative run, and the same mask is applied
to every configuration. Flagged observations are excluded from scoring rather
than repaired.

`results/ext_full/profile/dataset_summary.csv` additionally reports the
per-dataset counts, and §IV-A reports the reach of the mask on the evaluated
population: of the 84 eligible series exactly one loses any evaluable test
target.

## 6. Exact seed sets

`paper/tables/table_manifest.tex` and `results/ext_full/` — the manifest names
every experiment block, its stored artifact, its factor levels and **the seed
count of each block**. Regenerate it from the result files with:

```bash
python tools/make_manifest.py
```

It is generated from the stored results rather than transcribed, so it cannot
drift from the experiments. The reported grid is 4 networks × 4 windows ×
6 architectures × 2 representations × 10 seeds = **1,920 fitted models**; blocks
that use fewer seeds say so in the manifest, and the main multi-horizon study
uses three rather than ten.

Per-seed values, not just summaries, are released: every `*_perseed.csv` under
`results/ext_full/` carries the individual seed rows behind a reported mean.

## 7. Model configurations

`results/ext_full/*/config.json` — the configuration actually used by each
study, written by the runner at execution time.

Architectures, window grids and optimizer settings are also tabulated in
Table S-II (training, data and selection settings) and Table S-IX (forecasting
model configurations) of the supplementary material, whose sources are
`tools/` generators reading the same files.

Common to every trainable configuration: Adam, learning rate 10⁻³, batch size
64, at most 60 epochs, early stopping with patience 10 on validation point
error, and restoration of the best validation state.

## 8. Selection results

| What was selected | Where |
|---|---|
| Input windows, per dataset and architecture | `results/ext_full/crossdataset/`, `results/ext_full/crossseries/` |
| Shock weight α, fixed sweep and validation selection | `results/ext_full/alpha/`, `results/ext_full/alpha_ablation/`, `results/ext_full/alpha_fixed_epochs/`, `results/ext_full/alpha_validation/selection.csv` |
| Risk parameters (γ, τ_σ), MAE criterion and cost criterion | `results/ext_full/operational/`, `results/ext_full/cost_selection/`, `results/ext_full/cost_selection_wide/` |
| Restored early-stopping epochs | recorded alongside the per-seed rows of each study |

`results/ext_full/alpha/alpha_trace.csv` additionally carries the **per-epoch
trajectory of α** for every diagnostic run — 3,191 rows with the raw parameter,
α, the gradient, the shock base loss and the monitored value at each epoch.
This is the evidence behind §III-D1a: the gradient is non-negative in every
epoch and α anneals monotonically.

---

## What is not released, and why

**The enterprise backbone measurements (KOSPO).** Daily aggregated traffic from
a regional backbone operated by Korea Southern Power Co., Ltd., withheld under
confidentiality and security restrictions on the enterprise network
environment. `data.csv` is excluded by `.gitignore`; its schema is in `DATA.md`
so a holder of equivalent data can run the same code path. Its SHA-256 is in
`dataset/CHECKSUMS.sha256`.

All results that depend on KOSPO are reported alongside the three public
networks, so **the public portion of every analysis is independently
reproducible** without it.

**Per-observation prediction dumps (`*.npz`).** These store `y_true_level` and
`base` beside the forecasts, so publishing them would publish the very series
`data.csv` is withheld to protect. They are regenerated by the runners with
`--dump-preds`.

**Two per-seed proper-score files**, both named `proper_scores_perseed.csv`
(under `results/ext_full/proper_scores/` and
`results/ext_full/alpha_unweighted/proper_scores/`). They carry a
`mean sigma_level` column — a predictive standard deviation in the proprietary
series' own display units. The summary files beside them are released and carry
every number reported in the paper; `tools/analyze_proper_scores.py` regenerates
the per-seed files from the dumps.

**Publisher PDFs of the cited works** (`ref/`), which are other people's
copyright and which nothing in the paper depends on.

**Model checkpoints** and the rebuilt `dataset/*.csv`, the latter because they
carry a `Maximum Value` column that is a raw traffic level.

## Before you push

```bash
python check_before_push.py
```

The guard inspects what git is about to commit — by path and by CSV column name
— and exits non-zero if any raw traffic level would escape. It is not
decoration: it has caught a staged file that a manual review had passed.
