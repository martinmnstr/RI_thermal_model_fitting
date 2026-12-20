"""Out-of-sample evaluation: k-step-ahead prediction errors and learning curves."""

import numpy as np
import torch

from rcfit.augment import apply_inputs
from rcfit.fit import FitResult, fit_ml
from rcfit.kalman import kalman_filter, make_windows, to_tensors
from rcfit.models import Network, discrete_system


def kstep_forecasts(
    net: Network,
    params: dict[str, float],
    y: np.ndarray,
    u: np.ndarray,
    dt: float,
    horizons: list[int],
    warmup: int = 0,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Open-loop h-step-ahead forecasts of the zone temperatures, for each h in horizons.

    The Kalman filter runs over the whole series; from every filtered state at
    warmup <= t < T - max(horizons) the model is simulated h steps ahead without further
    data (measured inputs, as if the inputs were perfectly forecast) and the forecast for
    time t + h is stored. Returns the start indices and {h: forecasts (n_starts, m)},
    aligned with y[starts + h]. Held inputs (cond, `rcfit.augment`) stay at their value
    at the forecast origin.
    """
    if y.ndim == 1:
        y = y[:, None]
    p = {k: torch.tensor(v, dtype=torch.float64) for k, v in params.items()}
    with torch.no_grad():
        Ad, Bd, Qd, r = discrete_system(net, p, dt)
        data = to_tensors(make_windows(y, u), net.n_states, n_zero=net.n_disturb)
        data = apply_inputs(net, p, data)
        _, xf = kalman_filter(Ad, Bd, Qd, r, data, keep_states=True)
    xf, Ad, Bd = xf[0].numpy(), Ad.numpy(), Bd.numpy()
    m, H, T = net.n_zones, max(horizons), len(y)
    starts = np.arange(warmup, T - H)  # same starts for every horizon
    assert len(starts), "series too short for the largest horizon"
    x = xf[starts]
    step = _forecast_step(data, Bd)
    out = {}
    for h in range(1, H + 1):
        x = x @ Ad.T + step(starts, starts + h - 1)
        if h in horizons:
            out[h] = x[:, :m].copy()
    return starts, out


def _forecast_step(data: dict, Bd: np.ndarray):
    """drive(origins, t) (S, n) of forecast steps t from the origins, with held inputs
    (`rcfit.augment.apply_inputs`) at their origin values; data of one window."""
    uf = data.get("u_fc", data["u"])[0].numpy()
    cols = data.get("hold_col", [])
    if cols:
        hk, hv = data["hold_k"][0].numpy(), data["hold_v"][0].numpy()

    def drive(s: np.ndarray, t: np.ndarray) -> np.ndarray:
        out = uf[t] @ Bd.T
        for c, col in enumerate(cols):
            out = out + (hk[t, c] * hv[s, c])[:, None] * Bd[:, col]
        return out

    return drive


def kstep_rmse(
    net: Network,
    params: dict[str, float],
    y: np.ndarray,
    u: np.ndarray,
    dt: float,
    horizons: list[int],
    warmup: int = 0,
) -> dict[int, float]:
    """RMSE over all zones of h-step-ahead open-loop forecasts (see `kstep_forecasts`)."""
    if y.ndim == 1:
        y = y[:, None]
    starts, fc = kstep_forecasts(net, params, y, u, dt, horizons, warmup)
    return {h: float(np.sqrt(np.nanmean((f - y[starts + h]) ** 2))) for h, f in fc.items()}


def learning_curve(
    net: Network,
    y: np.ndarray,
    u: np.ndarray,
    init: dict[str, float],
    dt: float,
    train_steps: list[int],
    test: slice,
    horizons: list[int],
    test_warmup: int = 0,
    **fit_kwargs,
) -> list[dict]:
    """Refit on growing training windows y[:n] (warm start from the previous fit) and
    evaluate each fit on the same test slice. Shows how much data a model needs.
    """
    rows = []
    params = init
    for n in train_steps:
        res: FitResult = fit_ml(net, y[:n], u[:n], params, dt=dt, **fit_kwargs)
        params = res.params
        rmse = kstep_rmse(net, params, y[test], u[test], dt, horizons, test_warmup)
        rows.append(
            {
                "train_steps": n,
                "train_days": n * dt / 24,
                "nll_per_obs": res.nll / res.n_obs,
                "converged": res.converged,
                "seconds": res.seconds,
                **{f"rmse_{h}": v for h, v in rmse.items()},
                "params": params,
            }
        )
    return rows


def simulation_errors(
    net: Network, params: dict[str, float], y: np.ndarray, u: np.ndarray, dt: float, warmup: int
) -> np.ndarray:
    """Errors (T - warmup, m) of a pure simulation: the filter only sets the state at
    `warmup`, then the model runs on the measured inputs with no temperature feedback."""
    if y.ndim == 1:
        y = y[:, None]
    p = {k: torch.tensor(v, dtype=torch.float64) for k, v in params.items()}
    with torch.no_grad():
        Ad, Bd, Qd, r = discrete_system(net, p, dt)
        win = make_windows(y[: warmup + 1], u[: warmup + 1])
        data = apply_inputs(net, p, to_tensors(win, net.n_states, n_zero=net.n_disturb))
        _, xf = kalman_filter(Ad, Bd, Qd, r, data, keep_states=True)
        full = apply_inputs(net, p, {"u": torch.as_tensor(u, dtype=torch.float64)[None]})
    Ad, Bd = Ad.numpy(), Bd.numpy()
    x = xf[0, warmup].numpy()
    step = _forecast_step(full, Bd)  # held inputs at their value at `warmup`
    origin = np.array([warmup])
    out = np.empty((len(y) - warmup, net.n_zones))
    for t in range(warmup, len(y)):
        out[t - warmup] = x[: net.n_zones] - y[t]
        x = x @ Ad.T + step(origin, np.array([t]))[0]
    return out


def time_constants(net: Network, params: dict[str, float]) -> np.ndarray:
    """Time constants [h] of the network, -1 / eigenvalues of A, sorted ascending
    (thermal nodes only, without disturbance states)."""
    from rcfit.models import system

    p = {k: torch.tensor(v, dtype=torch.float64) for k, v in params.items()}
    n = net.n_nodes
    A = system(net, p)[0].numpy()[:n, :n]
    return np.sort(-1 / np.linalg.eigvals(A).real)
