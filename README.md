# Risk-Aware Network Traffic Forecasting under Rare Shock Events

### Conditional Benefits of Δ-Series Representation and Uncertainty-Aware Learning

Reference implementation and complete experimental artifacts for the manuscript
under review at *IEEE Transactions on Network and Service Management*
(TNSM-2026-12112).

**Seok Woo Park**¹, **Sung Sik Kim**¹, **Thiruvenkadam Srinivasan**², **Hyung-Jin Kim**³\*, **In-Ho Ra**⁴\*

¹ Corporate Research and Development Laboratory, JLT Company, Ltd., Incheon 22013, Republic of Korea — `swpark@jltx.ai`, `sskim@jltx.ai`
² School of Electrical Engineering, Vellore Institute of Technology, Vellore 632014, India — `thiruvenkadam.s@vit.ac.in`
³ Department of IT Applied System Engineering, Jeonbuk National University, Jeonju 54896, Republic of Korea — `kim@jbnu.ac.kr`
⁴ Department of Artificial Intelligence Convergence, Kunsan National University, Gunsan 54150, Republic of Korea — `ihra@kunsan.ac.kr`

\* Corresponding authors: `kim@jbnu.ac.kr`, `ihra@kunsan.ac.kr`

---

## What this repository is for

The paper's argument is that risk-aware forecasting components help
*conditionally*, and it makes that argument with a lot of numbers: replication
counts across 84 traffic series, rank correlations at four levels of
aggregation, coverage of predictive intervals, cost ratios, three forecast
horizons. A reader has to be able to check that those numbers came from
experiments rather than from a transcription.

So the repository ships the aggregated result files alongside the code, and one
command re-derives every load-bearing number in the manuscript from them:

```bash
python tools/audit_numbers.py --results results/ext_full
```

```
137/137 checks passed
Every audited number in the manuscript traces to a result file.
```

That check needs no GPU, no network and none of the traffic data — only Python
with pandas and scipy. It is the fastest way to verify the paper.

## Quick start

```bash
pip install -r requirements.txt

# verify every number in the manuscript against the shipped artifacts
python tools/audit_numbers.py --results results/ext_full

# regenerate every LaTeX table in paper/tables/ from those same artifacts
python tools/make_paper_tables.py --results results/ext_full --out paper/tables

# redraw Figs. 2-5 for the manuscript (vector PDF, no in-image titles)
python tools/make_paper_figures.py --results results/ext_full \
    --out IEEE-TNSM-LaTex/figures
```

All three read only files under `results/`. Nothing is retrained.

## Repository layout

```
.
├── src/                          library: data, models, losses, metrics, pipeline
│   ├── pipeline.py               the experiment protocol — splits, training, scoring
│   ├── datasets.py               benchmark registry and series screening
│   ├── models.py                 LSTM / GRU / Transformer / Informer / DLinear / NLinear
│   ├── losses.py  risk.py        Eq. (6)-(11)
│   ├── metrics.py                MASE, sMAPE, nMAE, shock-subset scoring
│   ├── heterogeneity.py          series descriptors and the headroom analysis
│   └── figures_ext.py            Fig. 2-5
├── run_extension_pipeline.py     one command that runs studies 1-5 and draws the figures
├── run_crossdataset.py           Study 1  cross-network evaluation, S1-S6 ladder
├── run_crossseries.py            Study 2  per-series replication and heterogeneity
├── run_tau_sensitivity.py        Study 3  shock-threshold sensitivity
├── run_uncertainty_calibration.py Study 4 uncertainty quality (post hoc)
├── run_operational_ext.py        Study 4  decision-oriented cost (post hoc)
├── run_horizon.py                Study 5  direct multi-horizon forecasting
├── tools/
│   ├── build_public_datasets.py  rebuilds the public benchmarks from their archives
│   ├── dataset_profile.py        Table 2
│   ├── make_paper_tables.py      every LaTeX table in paper/tables/
│   ├── make_paper_figures.py     Figs. 2-5 as vector PDF into the LaTeX tree
│   ├── audit_numbers.py          re-derives the manuscript's numbers (137 checks)
│   └── check_horizon_equivalence.py  asserts H=1 reduces to the one-step pipeline
├── results/ext_full/             the artifacts the paper reports
├── paper/                        final manuscript PDF and generated tables
├── IEEE-TNSM-LaTex/              IEEEtran manuscript source and its figures
├── supplementary/                analyses NOT reported in the manuscript
├── docs/                         research plan and extended notes
├── check_before_push.py          refuses to let confidential files reach a commit
└── Dockerfile  docker-compose.yml
```

## Where each number in the paper comes from

| Paper | Content | Produced by | Artifact |
|---|---|---|---|
| Table 2 | Benchmark summary | `tools/dataset_profile.py` | `results/ext_full/profile/dataset_summary.csv` |
| Tables 3–4 | Model and training settings | fixed in `src/models.py`, `src/pipeline.py` | — |
| Table 5, §5.1 | Cross-network Δ-series effect | `run_crossdataset.py` | `crossdataset/paper_ext_table_delta_by_dataset.csv` |
| §5.1 | 84-series replication, global and shock | `run_crossseries.py` | `crossseries/paper_ext_table_crossseries_replication.csv` |
| Fig. 2, §5.2 | Headroom ↔ Δ-series benefit | `run_crossseries.py` | `crossseries/heterogeneity_*.csv` |
| §5.2 | Architecture-level headroom (20 cells) | `run_crossdataset.py` | `crossdataset/arch_headroom_*.csv` |
| §5.2 | NLinear reparameterization control | `run_crossdataset.py` | `crossdataset/paper_ext_table_reformulating_control.csv` |
| Fig. 3, §5.3 | Successive configuration effects | `run_crossdataset.py` | `crossdataset/paper_ext_table_ladder.csv`, `table_ladder_paired_tests.csv` |
| Fig. 4, §5.4 | Uncertainty quality of \(S_5\) | `run_uncertainty_calibration.py` | `calibration/paper_ext_table_calibration.csv` |
| Fig. 5, §5.4 | Shock-threshold sensitivity | `run_tau_sensitivity.py` | `tau/tau_component_effects.csv` |
| §5.4 | Asymmetric decision cost | `run_operational_ext.py` | `operational/paper_ext_table_cost_replication.csv` |
| Table 6, §5.5 | Multi-horizon behaviour | `run_horizon.py` | `horizon/paper_ext_table_horizon_*.csv` |
| §4.2 | \(H=1\) implementation equivalence | `tools/check_horizon_equivalence.py` | prints `MISMATCHES: 0` |

## Reproducing the experiments from scratch

### 1. Build the public benchmarks

Abilene, GÉANT and CESNET are redistributable from their original archives, so
the repository carries the builder rather than the data:

```bash
python tools/build_public_datasets.py --source all --freq hourly
```

See [`DATA.md`](DATA.md) for the archives, the contamination rule applied during
benchmark construction, and why the KOSPO series are not included.

### 2. Run the studies

```bash
python run_extension_pipeline.py --preset full --out results/ext_full
```

Presets: `smoke` (minutes, one network), `quick` (~1 h, reduced seeds and series
cap), `full` (the configuration the manuscript reports). Individual stages can
be skipped with `--skip profile,crossdataset,...`.

Wall clock for `--preset full` on a single NVIDIA GeForce RTX 5070 Ti:

| Stage | Configuration | Time |
|---|---|---|
| 0 · dataset profiling | — | 1.0 min |
| 1 · cross-network + ladder | 10 seeds | 147.2 min |
| 2 · cross-series + heterogeneity | 5 seeds × 84 series | 187.2 min |
| 3 · shock-threshold sensitivity | 5 seeds × 4 thresholds | 26.9 min |
| 4 · decision-oriented evaluation | post hoc | 0.0 min |
| 5 · multi-horizon | 5 seeds × 3 horizons | 196.0 min |
| 6 · uncertainty calibration | post hoc | 0.3 min |
| 7 · figures | — | 0.1 min |
| **Total** | | **≈ 9.3 h** |

Stages 4 and 6 read the prediction dumps stage 1 writes, so they cost nothing
extra — but those dumps store ground-truth traffic levels and are therefore not
distributed (see `.gitignore`). Stage 1 must be run before either can be
re-executed; their outputs are shipped as CSV under `results/ext_full/`.

### 3. Docker

```bash
docker compose run --rm ext
```

## Experimental protocol, in short

- **Split.** Each series is divided chronologically into 64% fitting / 16%
  validation / 20% held-out test. The validation subset is used for early
  stopping, for selecting the risk-inference parameters, and for nothing else;
  it never contributes a gradient update. Standardization constants and the
  auxiliary head's positive class weight come from the fitting subset alone.
- **Uniform training.** Every trainable configuration uses the same optimizer,
  the same 60-epoch cap, early stopping with patience 10 on validation
  point-prediction error, and restoration of the best state — so successive
  configurations differ in the component under test and not in how they were
  fitted.
- **Matched evaluation.** At a fixed window length, compared configurations are
  scored on identical test targets under identical contamination masks, so a
  paired difference is a difference in the model rather than in the sample.
- **Cumulative ladder.** Each component is measured against the configuration
  immediately preceding it (\(S_k\) vs \(S_{k-1}\)), never against a stage two
  steps back.

## Supplementary analyses

[`supplementary/`](supplementary/) holds two analyses that are **not reported in
the manuscript** and are kept for follow-up work. They are documented in
[`supplementary/README.md`](supplementary/README.md) and nothing in the main
pipeline depends on them.

## Data availability

The KOSPO enterprise backbone measurements are confidential and are not
distributed; the three public benchmarks are rebuilt from their original
archives by `tools/build_public_datasets.py`. Aggregated result files under
`results/` contain error metrics only. Prediction dumps (`*.npz`) and the raw
measurements (`data.csv`) are excluded by `.gitignore`, and
`check_before_push.py` fails loudly if either ever reaches the index:

```bash
python check_before_push.py
```

Details in [`DATA.md`](DATA.md).

## Citation

```bibtex
@article{park2026riskaware,
  title   = {Risk-Aware Network Traffic Forecasting under Rare Shock Events:
             Conditional Benefits of {$\Delta$}-Series Representation and
             Uncertainty-Aware Learning},
  author  = {Park, Seok Woo and Kim, Sung Sik and Srinivasan, Thiruvenkadam and
             Kim, Hyung-Jin and Ra, In-Ho},
  journal = {IEEE Transactions on Network and Service Management},
  year    = {2026},
  note    = {Manuscript TNSM-2026-12112, under review}
}
```

## Funding

This research was supported by the International Students and Local Industry
Linkage Project (No.: RS-2026-25535088), funded by the Ministry of Trade,
Industry and Energy (MOTIE) and administered by the Korea Institute for
Advancement of Technology (KIAT).

## License

Code is released under the [MIT License](LICENSE). The manuscript itself is
published under CC BY 4.0 by the authors.
