"""Bridge to the R baseline: write inputs + JSON spec, run Rscript, read JSON results."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from rcfit.models import Network, drift_equations

R_DIR = Path(__file__).resolve().parent.parent / "r"


def rscript() -> str:
    """Rscript executable from RCFIT_RSCRIPT, else from PATH."""
    return os.environ.get("RCFIT_RSCRIPT", "Rscript")


def ctsm_available() -> bool:
    """True if Rscript runs and ctsmTMB can be loaded."""
    try:
        cmd = [rscript(), "-e", "library(ctsmTMB)"]
        return subprocess.run(cmd, capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


def fit_ctsm(
    net: Network,
    y: np.ndarray,
    u: np.ndarray,
    init: dict[str, float],
    dt: float,
    work_dir: Path,
    p0: float = 1.0,
    bounds: tuple[float, float] = (1e-3, 1e3),
) -> dict:
    """Fit `net` with ctsmTMB (linear Kalman filter, method "lkf") via r/fit_ctsm.R.

    Uses the same initial state convention as rcfit.kalman: zones at the first
    observation, hidden nodes at their mean, covariance p0 * I. Parameter bounds are
    relative to the initial values (lower = init * bounds[0], upper = init * bounds[1]).
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    if y.ndim == 1:
        y = y[:, None]
    zones = [net.node(i) for i in range(net.n_zones)]
    df = pd.DataFrame({"t": np.arange(len(y)) * dt, "Ta": u[:, 0], "Ps": u[:, 1]})
    for i, z in enumerate(zones):
        df[f"Ph{z}"] = u[:, 2 + i]
        df[f"y{z}"] = y[:, i]
    df.to_csv(work_dir / "data.csv", index=False)
    x0 = [*y[0], *([float(np.mean(y[0]))] * net.n_hidden)]
    spec = {
        "states": [f"T{net.node(k)}" for k in range(net.n_states)],
        "system": drift_equations(net),
        "obs": [{"name": f"y{z}", "state": f"T{z}", "sd": f"e_{z}"} for z in zones],
        "inputs": ["Ta", "Ps", *(f"Ph{z}" for z in zones)],
        "params": {
            k: {"init": v, "lower": v * bounds[0], "upper": v * bounds[1]} for k, v in init.items()
        },
        "x0": x0,
        "p0": p0,
        "data": str(work_dir / "data.csv"),
        "out": str(work_dir / "result.json"),
    }
    (work_dir / "spec.json").write_text(json.dumps(spec, indent=1))
    # ctsmTMB compiles C++; the compiler of a conda/micromamba R sits next to Rscript
    env = {**os.environ, "PATH": f"{Path(rscript()).parent}{os.pathsep}{os.environ['PATH']}"}
    proc = subprocess.run(
        [rscript(), str(R_DIR / "fit_ctsm.R"), str(work_dir / "spec.json")],
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"fit_ctsm.R failed:\n{proc.stdout[-3000:]}\n{proc.stderr}")
    return json.loads((work_dir / "result.json").read_text())
