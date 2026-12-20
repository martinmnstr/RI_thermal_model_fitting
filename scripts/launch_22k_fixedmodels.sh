#!/bin/bash
# Run 22 of notes/21_constrained_augment.md: waits until the user's thread count is below
# 400 (6 workers + launcher add ~35 threads; server limit 512), then starts run_06.
# Usage: nohup bash scripts/launch_22.sh > runs/22k_fixedmodels.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
set -a; source .env; set +a
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2
PY=${PY:-.venv/bin/python}
while [ "$(ps -L -u "$(id -u)" | wc -l)" -ge 400 ]; do sleep 60; done
echo "$(date +%H:%M) threads $(ps -L -u "$(id -u)" | wc -l): starting run B"
exec "$PY" scripts/run_06_overnight.py configs/22k_fixedmodels.yaml --workers ${WORKERS:-6}
