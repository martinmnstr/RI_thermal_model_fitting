# Conventions

Research code: optimise for readability and fast iteration, not for production.
The human owner decides architecture and reviews every change.

## Where code runs
- Target: Linux server (uv env, R installed). Cloud sessions (Linux) are fine for tests
  and small synthetic checks.
- Fits run on the CPU, one thread per process: export
  `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2` and size
  worker pools with `rcfit.runs.safe_workers` (servers with a per-user thread cap kill the
  session when it is exceeded).

## Workflow
- One branch + PR per step. Small, focused diffs.
- Every step has an **exploration gate**: run on a small subset (synthetic data, then
  1-3 buildings), record findings and open questions, and wait for the owner's approval
  before running on the full dataset.
- Ask before adding dependencies, new top-level folders or abstractions.

## Code style
- Plain functions and dataclasses; classes only where state is real (e.g. torch modules).
- No speculative generality: build for the current step only.
- Short modules, explicit names, type hints on public functions, short docstrings.
- `ruff format` + `ruff check`. Tests are fast, use synthetic data, and check behaviour
  (e.g. "fit recovers known R and C"), not plumbing.
- Exploration lives in `scripts/explore_*.py` as `# %%` percent-scripts; analyses of
  finished runs in `scripts/analyse_*.py`.

## Experiments
- One YAML in `configs/` per experiment, loaded via `rcfit.runs.load_config`.
- Every run writes to `runs/<date>_<name>/` (config copy, metrics, plots) via
  `rcfit.runs.make_run_dir`. Never write outputs elsewhere. `runs/` is gitignored; only
  small outputs cited in the report are force-added.
- Data path comes from the `RCFIT_DATA` env var; never hardcode paths or commit data.
  External datasets (NEST/UMAR, Leprince) live in `$RCFIT_DATA/../dataset_ext/`.
- Fix random seeds; log what is needed to reproduce a run.
- Tree runs: `scripts/run_06_overnight.py <config> [<run dir>] --workers N`; resume-safe
  through claim files (a killed tree restarts from scratch).

## R baseline
- ctsmr / ctsmTMB serve as reference implementation to validate the PyTorch models.
- Bridge: Python writes inputs (parquet/CSV) + a JSON spec, calls `Rscript r/<script>.R`,
  and reads JSON results back. R scripts must run standalone.

## Settled decisions (with the evidence behind them)
Revisit only with new evidence; the report has the numbers.

Fitting
- Kalman-filter maximum likelihood in PyTorch; matches ctsmTMB (parameters within ~1e-5,
  same NLL) on 1R1C, 2R2C and two zones (`scripts/compare_ctsm.py`).
- Windowed, batched filter (7 d windows + 2 d warm-up) as a parallel scan on the CPU in
  float64. GPU and float32 / mixed precision were slower or picked worse models.
- Qd by Van Loan on a substep + doubling. The plain Van Loan form overflowed for
  tau_min < 0.015 h; runs before run 12 are affected and not trusted.
- Default loss `kstep_w`: multi-step loss weighted ~1/h. It keeps the 6-24 h quality of
  plain k-step at a small cost at 15 min; plain k-step was dropped.
- Fit and select with the same metric (kstep_w trees select on validation kstep_w).
- Parameter bounds, but wide: without them 2R2C ran away (C ~1e9, R ~1e-9).

Data
- ThermBuild simulations (958 buildings) are the main data; the 2 real houses raw, gaps
  skipped.
- Heat is never flow-gated; the total heat is always kept in the room split. Gains of
  merged rooms go to the living room. Negative heat = cooling, only valves clipped to [0, 1].
- Unknown inputs (ventilation, windows, internal gains) are not model inputs; the simulator
  signals serve only as an oracle bound.
- Split: training weeks in the heating season, validation directly after, test after that
  and in the next season. Forecast horizon of interest: up to 24 h (MPC use).
- Multi-zone score: mean over rooms; per-room errors are kept.

Structure search (final protocol, `configs/12_final.yaml`, `configs/13_full.yaml`)
- Middle-way search: full start, parameter prune (R > 1000 K/kW) after the first fit and
  every 3rd accepted forward step, no "hidden on X" move, room cap rooms + 3.
- Successive halving: all candidates 20 iterations, best 30 % (at least 3) continue to 100;
  final and trial refits 200. Candidates fitted warm, the winner of each step refitted cold.
- 4 training weeks for the search; refit the found structure on a year for seasonal use
  (seasonal transfer is the largest error source).
- Not adopted: end-of-search physical prune, early stop at 2-3 % gain, stacking near-tied
  moves, zero-fit candidate ranking, 10-iteration screens (tail risk).
- Report structure statistics, not single structures: search paths diverge at near ties.
- Known weak spot: the 2-week validation window; a quarter to a third of accepted moves
  worsen the 24 h test error.

Augmentation
- Disturbance states (rw, ou, osc) and elements (four, cond, rh, tset) are optional
  per-room `Network` elements; the default reproduces the plain RC model exactly.
- Augmenting after the search is about as good as inside it and far cheaper; inside the
  search the elements absorb physics (envelope losses, slow masses).
- Neural elements were no better than Fourier gain + conductance.
