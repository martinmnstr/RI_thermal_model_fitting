"""Automatic RC model fitting for buildings."""

import os

# One thread per process by default: we parallelise over processes, and the server caps
# threads per user (ulimit -u 512) while BLAS/OpenMP would start one thread per core
# (128). Must run before numpy/torch are imported; R subprocesses inherit it.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
