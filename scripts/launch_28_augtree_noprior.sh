#!/bin/bash
# Run 28 (notes/25l): waits until the thread count is below 400, then starts run_06.
# 400 (6 workers + launcher add ~35 threads; server limit 512), then starts run_06.
# Usage: WORKERS=24 nohup bash scripts/launch_28_augtree_noprior.sh > runs/28_augtree_noprior.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
set -a; source .env; set +a
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2
PY=${PY:-.venv/bin/python}
while [ "$(ps -L -u "$(id -u)" | wc -l)" -ge 400 ]; do sleep 60; done
echo "$(date +%H:%M) threads $(ps -L -u "$(id -u)" | wc -l): starting run B"
exec "$PY" scripts/run_06_overnight.py configs/28_augtree_noprior.yaml --workers ${WORKERS:-6}
