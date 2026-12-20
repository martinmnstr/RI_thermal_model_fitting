# Automatic RC Model Fitting for Buildings

Code and report of a research internship at TUM (Energy Management Technologies):
automatic structure search and fitting of multi-zone resistance-capacitance (RC) thermal
models, extended with data-driven augmentation elements.

- **RQ1** How can RC models be created and fitted automatically to multi-zone data?
- **RQ2** How do they perform (accuracy, compute)? How are structures and parameters distributed?
- **RQ3** How can RC models be combined with data-driven elements to capture non-structural behaviour?

The report is [`docs/report/main.pdf`](docs/report/main.pdf) (source `main.typ`).

## Layout

```
rcfit/         Python package: RC networks, Kalman-filter fitting, structure search, augmentation
r/             R baseline (ctsmTMB), called from Python via Rscript
scripts/       run entry points, analyses of finished runs, figure scripts
configs/       YAML configs of the experiments in the report
runs/          small outputs (tables, CSVs) of the runs cited in the report
tests/         fast checks on synthetic data
docs/report/   report source, bibliography and figures
docs/figures/  further figures from the experiments, not in the report
```

## Setup (Linux, no root needed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh          # uv
"${SHELL}" <(curl -L micro.mamba.pm/install.sh)          # micromamba, only for R
micromamba create -n r -c conda-forge r-base compilers
uv sync                                                  # Python env from uv.lock
micromamba run -n r Rscript r/install.R                  # R baseline packages
cp .env.example .env                                     # set RCFIT_DATA, RCFIT_RSCRIPT
uv run pytest                                            # fast checks
```

Fits run on the CPU with one thread per process; export
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` before starting worker pools.

## Data

- **ThermBuild** (Raisch et al. 2026, arXiv 2606.01994), 958 simulated buildings and two real
  houses: <https://fordatis.fraunhofer.de/handle/fordatis/486> (doi 10.24406/fordatis/445),
  CC BY-SA 4.0. Expected layout: `$RCFIT_DATA/sim/*.csv` and `$RCFIT_DATA/measure/*.csv`.
- **NEST/UMAR** (Di Natale et al. 2022) and the **Leprince et al. (2022)** houses for the
  external comparisons, under `$RCFIT_DATA/../dataset_ext/`.

The data is not part of this repository.

## Reproducing the report

| report item | run (config) | script |
|---|---|---|
| PyTorch vs ctsmTMB validation | `02_compare_ctsm` | `scripts/compare_ctsm.py` |
| Structure search, 72 + 888 buildings | `12_final`, `13_full` | `scripts/run_06_overnight.py` |
| Final protocol, 12 training weeks | `23_final_w12` + `26_w12_more` | `scripts/launch_23_final_w12.sh`, `scripts/analyse_23_final.py` |
| Loss vs horizon (Fig. f03) | `22k_fixedmodels` | `scripts/launch_22k_fixedmodels.sh` |
| Search statistics | `25b_verify_search` | `scripts/analyse_25b_search.py` |
| Season matrix, heating table | `25k_season_struct`, `25k_heating` | `scripts/analyse_25c_season12.py`, `scripts/analyse_25k_season.py`, `scripts/analyse_25k_heating.py` |
| Error shares, residuals | `25g_error_shares_test`, `28_residuals` | `scripts/analyse_25c_error_shares.py`, `scripts/analyse_28_residuals.py` |
| Augmentation comparison | `28_augtree_noprior`, `28_aug_grid` | `scripts/launch_28_augtree_noprior.sh`, `scripts/analyse_25l_aug_compare.py` |
| NEST/UMAR comparison | `15_nest_full` | `scripts/explore_15_nest_full.py` |
| Leprince houses | `29_leprince` | `scripts/explore_29_leprince.py` |

Figures: `uv run python scripts/figures_report.py [f03 f04 ...]` writes
`docs/report/figures/`. Report: `typst compile --root docs docs/report/main.typ`
(typst >= 0.14, font TeX Gyre Termes).

Not included: the per-tree JSON files of runs 12, 13 and 23 (about 1.4 GB), which
figures f04, f06 and f13 read. They are recreated by rerunning those configs.
`runs/<run>/tables.md` holds the numbers each run contributes to the report.
Some code comments refer to `notes/`, the working notes of the project. They are not
part of this repository.

## Further figures

`docs/figures/` holds figures from the experiments that did not make it into the report,
drawn by `scripts/figures_presentation.py`:

| figure | content |
|---|---|
| `b01_single_vs_multi` | multi-zone models give per-room forecasts, not a better house mean |
| `b03_lr_vs_val` | likelihood-ratio test vs kstep_w selection on the single-zone ladder |
| `b05_tree_length` | search path length, gain and cost (runs 12 + 13) |
| `b09_season_by_vent` | season matrix at 24 h by ventilation type |
| `b13_elements_fixed` | augmentation elements on fixed structures |
| `b14_insearch_cost` | augmentation inside the search: accuracy vs compute |
| `b16_nest_season` | NEST/UMAR comparison per season |
| `b20_nn_augment` | neural elements vs simple daily profiles |
| `b21_nn_length` | MLP element vs training length |
| `b22_constrained` | constrained augmentation elements |
| `f09_augmentation` | augmentation captures unmodelled effects |
| `f11_discovered_structure` | structures discovered with augmentation |

## Use of AI tools

Code, analyses and figures were developed with AI assistance (Anthropic Claude) and
reviewed by the author; see the report. `CLAUDE.md` holds the conventions given to the
coding agent.

## License

Code: MIT, see [LICENSE](LICENSE). The outputs in `runs/` are derived from ThermBuild and
are shared under CC BY-SA 4.0, as the dataset is.
