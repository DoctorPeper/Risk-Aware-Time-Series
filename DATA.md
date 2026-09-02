# Data

## The enterprise measurements are not in this repository

The KOSPO series are daily aggregated traffic from a regional backbone network
operated by Korea Southern Power Co., Ltd. Those measurements are confidential
and are deliberately excluded from version control:

> The data presented in this study are not publicly available due to
> confidentiality and security restrictions related to the enterprise network
> environment.

To run the KOSPO experiments you must supply the file yourself as `data.csv` in
the repository root, with the schema below. Everything else in the benchmark is
public and rebuildable.

### Schema of `data.csv`

| Column | Type | Notes |
|---|---|---|
| `Region` | string | `Jinju`, `Bundang`, `Samcheon`, `Yeongdong`, `Yeongheung`, `Yeosu`, `Jinju_ERP_Center` |
| `Traffic` | string | `Input` or `Output` |
| `date` | date | daily, `YYYY-MM-DD HH:MM:SS` |
| `Maximum Value` | float | daily peak volume, GB |

`tools/build_public_datasets.py` writes the public benchmarks in exactly this
schema, so `src/data_utils.load_series` reads all four networks through one code
path.

## The public benchmarks are rebuilt, not shipped

The three public traces are large (hundreds of MB unpacked) and are
redistributable from their original releases, so the repository carries the
builder instead of the data. Place the source archives under `dataset/` and run:

```bash
python tools/build_public_datasets.py --source all --freq hourly
```

| Network | Source archive | Period | Native resolution |
|---|---|---|---|
| Abilene (Internet2 backbone) | `AbileneTM-all.tar` | 2004-03-01 – 2004-08-15 | 5 min traffic matrices |
| GÉANT (pan-European research backbone) | `traffic-matrices-anonymized-v2.tar.bz2` | 2005-01-01 – 2005-04-29 | 15 min XML matrices |
| CESNET (Czech national research network) | `institutions.tar.gz` | 2020 | 1 h per-institution flow aggregates |

The CESNET aggregates are the CESNET-TimeSeries24 release
(Koumar et al., *Scientific Data* 12(1):338, 2025,
<https://doi.org/10.1038/s41597-025-04603-x>).

Conventions the builder applies, all documented in its module docstring:

- A node's series is the traffic it **originates**, summed over destinations.
- **Self-traffic (`src == dst`) is excluded** by default: it never traverses a
  backbone link, so it is not the quantity a capacity planner forecasts. It is
  3–29% of a node's total in Abilene, so the choice is material.
  `--include-self` restores it and then reproduces the previously distributed
  daily CSVs bit-for-bit (checked with `--verify`).
- A partially observed GÉANT bin is the **mean** over the intervals actually
  present, rescaled by the nominal interval count, so it stays on the same
  scale as a fully observed bin.
- **No bin is ever interpolated.** A bin with no observation is dropped, so
  shock labelling never sees a fabricated value.

Reconstruction was verified against the original archives with a maximum
relative deviation of 0 for Abilene and 5.06 × 10⁻¹⁶ for GÉANT.

## Contamination rule

A small fraction of contaminated observations in the GÉANT traces (under 0.1%
of samples) inflated the standard deviation of traffic changes enough to
interfere with shock identification. The rule below was fixed **during benchmark
construction**, before any comparative forecasting run, and held constant across
every configuration afterwards, so preprocessing cannot depend on the method
being evaluated:

- **Network level** — flagged when at least one quarter of the series
  simultaneously exceed 25 times their respective medians.
- **Series level** — flagged when values are non-positive or exceed 100 times
  the series median.

No lower-tail clipping is applied. Flagged observations are excluded from
scoring rather than repaired, and the same mask is applied to every
configuration compared on a series.

## What is safe to commit, and what is not

`.gitignore` blocks two categories outright:

- **`data.csv`** — the raw enterprise measurements.
- **`*.npz`** — the prediction dumps written by stage 1. These store
  `y_true_level` and `base` alongside the forecasts, so committing them would
  publish the very series `data.csv` is withheld to protect.

Everything under `results/` that *is* committed contains error metrics,
correlations, counts and p-values — quantities that already appear in the
manuscript. Model checkpoints and the rebuilt `dataset/*.csv` are also excluded:
the latter carry a `Maximum Value` column, which is a raw traffic level.

Run the guard before every push:

```bash
python check_before_push.py
```

It inspects what git is about to commit — by path and by CSV column name — and
exits non-zero if any raw traffic level would escape.
