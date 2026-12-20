#!/bin/bash
# Run 26 (owner 2026-11-27, notes/25i): runs 12w / 12w+ on 12 more samples sM..sX (216 buildings).
# Starts run_06 with a few workers, then the governor fills the free cores (CORES, MAX_THREADS).
# Samples run in order, plain and augmented tree per sample, so stopping early leaves complete,
# balanced, paired samples.
# Usage: nohup bash scripts/launch_26_w12_more.sh > runs/26_w12_more.log 2>&1 &
# Pause: echo 0 > <run>/max_workers and kill the governor (workers finish their trees).
cd "$(dirname "$0")/.." || exit 1
set -a; source .env; set +a
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2
PY=${PY:-$PWD/.venv/bin/python}
CFG=configs/26_w12_more.yaml
"$PY" scripts/run_06_overnight.py $CFG --workers ${WORKERS:-6} &
for _ in $(seq 60); do  # wait for the run dir
    RUN=$(ls -d runs/*_26_w12_more 2>/dev/null | tail -1)
    [ -n "$RUN" ] && [ -f "$RUN/jobs.json" ] && break
    sleep 10
done
[ -z "$RUN" ] && { echo "no run dir"; exit 1; }
echo "$(date +%H:%M) run dir $RUN; starting governor"
exec bash scripts/governor.sh $CFG "$RUN"
