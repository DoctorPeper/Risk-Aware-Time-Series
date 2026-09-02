# Supplementary analyses

Neither analysis here is reported in the manuscript. Both are kept because they
answer questions a reader of the paper may reasonably raise, and because the
code that produces them is already written and verified. Nothing in the main
pipeline depends on either; both are run from the repository root.

---

## 1. Does the shock-eligibility screen select the favourable series?

```bash
python supplementary/run_global_all_series.py \
    --datasets default --seeds 0,1,2,3,4 \
    --eligible results/ext_full/crossseries \
    --out results/ext_full/global_all_series
```

The cross-series analysis in Section 5.1 is conditional on the 84 series that
carry at least 10 evaluable test shock targets — the other 25 registered series
are never trained. A sceptical reading of that is that the screen quietly keeps
the series where the Δ-series representation happens to work. The global
contrast needs no shock subset, so it can be recomputed on the excluded series
and on all 109 together.

It does not: the Δ-series representation improves global MAE in 76 of 109
series (sign test *p* = 4.7 × 10⁻⁵) and in 22 of the 25 series the screen
*excluded* (*p* = 1.6 × 10⁻⁴), and the correlation between a series' test-shock
count and its Δ-series gain is **negative** (ρ = −0.339, *p* = 3.0 × 10⁻⁴). The
screen retains the *less* favourable series, so the reported result is
conservative rather than selected.

The same run also weakens one claim, which is why it is worth keeping: the
within-network headroom correlation falls from ρ = 0.448 on the 84 eligible
series to ρ = 0.188 (*p* = 0.050) on all 109, and reverses sign on GÉANT. The
mechanism is that headroom measures shortfall against *persistence*, and on
smooth low-shock series persistence is already a strong baseline — so headroom
is low while differencing still helps. Beating persistence and handling
non-stationarity are not the same property.

These numbers are covered by `tools/audit_numbers.py`.

---

## 2. Headroom estimated before the test period

```bash
python supplementary/run_prospective_headroom.py \
    --datasets default --seeds 0,1,2,3,4 --min-shocks 10 \
    --out results/ext_full/prospective \
    --reference results/ext_full/crossseries/per_series_effects.csv
```

**Not yet run.** The script is complete and its reduction and analysis paths are
verified, but no results are distributed for it.

Section 5.2 defines headroom as the level model's test-period error relative to
a naive scaling reference, and the Δ-series benefit as the reduction from that
same level-model error. The two share a term, and the manuscript says so in its
limitations: part of their association could be produced by the shared baseline
alone. Section 6 leaves a prospectively defined headroom measure as future work.

This script is that measure. It scores the level model a second time on the
held-out monitoring slice — excluded from fitting, from the standardization
constants and from every gradient update — against the no-change error on
exactly those targets:

$$\mathcal{H}^{\mathrm{val}}_i = \mathrm{MAE}^{\mathrm{val}}_{i,\mathrm{level}}
  \;/\; E^{\mathrm{val}}_{i,\mathrm{naive}}$$

and correlates it with the unchanged test-period benefit. Predictor and outcome
then share no observation at all. Three further quantities come out of the same
run: how faithfully the development-period estimate tracks the retrospective
one, whether the benefit itself is stable from development to test, and what a
deployment-time screening rule (`H_val > 1`) would actually have selected.

Two safeguards are built in. `score_val=True` adds only eval-mode forward
passes and consumes no randomness, so the run must reproduce the test-period
numbers already in `crossseries/per_series_effects.csv`; `--reference` checks
that and prints the largest disagreement before any correlation is reported.
And `--reaggregate` recomputes every table from the stored per-seed frame
without training anything.

Cost: roughly 70–90 minutes on a single RTX 5070 Ti (stages S1 and S2 only,
84 series × 5 seeds). Smoke test first:

```bash
python supplementary/run_prospective_headroom.py \
    --datasets kospo_daily --seeds 0 --max-series 2 \
    --out results/_smoke_prospective \
    --reference results/ext_full/crossseries/per_series_effects.csv
```

If the reproduction check reports a relative disagreement above 1e-9, stop:
training is not deterministic on that machine and nothing downstream can be
quoted.
