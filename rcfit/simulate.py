"""Synthetic inputs and RC network simulation with known parameters."""

import numpy as np
import torch

from rcfit.models import Network, discrete_system, parse_network


def make_inputs(n_days: float, n_zones: int = 1, dt: float = 0.25, seed: int = 0) -> np.ndarray:
    """Synthetic winter inputs [Ta, Ps, Ph_z0, ...] with shape (T, 2 + n_zones).

    Ta: daily sine + slow random walk. Ps: clear-sky day bell scaled by daily cloudiness.
    Ph per zone: independent pseudo-random on/off heating held 1-12 h (open loop).
    Zone 0 gets 4 kW, other zones 1-3 kW.
    """
    rng = np.random.default_rng(seed)
    T = int(round(n_days * 24 / dt))
    t = np.arange(T) * dt
    hour = t % 24
    walk = np.cumsum(rng.normal(0, 0.15, T)) * np.sqrt(dt)
    Ta = 3 + 4 * np.sin(2 * np.pi * (hour - 9) / 24) + walk
    clouds = rng.uniform(0.1, 1.0, int(n_days) + 2)[(t // 24).astype(int)]
    Ps = 0.5 * clouds * np.clip(np.sin(np.pi * (hour - 7) / 10), 0, None) * (hour >= 7)
    Ph = np.zeros((T, n_zones))
    for i in range(n_zones):
        power = 4.0 if i == 0 else rng.uniform(1, 3)
        k, on = 0, bool(rng.integers(2))
        while k < T:
            hold = int(rng.integers(1, 13) / dt)
            Ph[k : k + hold, i] = power * on
            k, on = k + hold, not on
    return np.column_stack([Ta, Ps, Ph])


def simulate(
    net: Network,
    params: dict[str, float],
    u: np.ndarray,
    dt: float = 0.25,
    x0: np.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate the stochastic model exactly. Returns states (T, n) and y (T, n_zones)."""
    rng = np.random.default_rng(seed)
    p = {k: torch.tensor(v, dtype=torch.float64) for k, v in params.items()}
    Ad, Bd, Qd, r = (t.numpy() for t in discrete_system(net, p, dt))
    n = Ad.shape[0]
    Lq = np.linalg.cholesky(Qd + 1e-12 * np.eye(n))
    x = np.full(n, 20.0) if x0 is None else np.asarray(x0, dtype=float)
    xs = np.empty((len(u), n))
    for k in range(len(u)):
        xs[k] = x
        x = Ad @ x + Bd @ u[k] + Lq @ rng.normal(size=n)
    y = xs[:, : net.n_zones] + rng.normal(size=(len(u), net.n_zones)) * np.sqrt(r)
    return xs, y


def synthetic_building(
    spec: dict, n_days: float, dt: float, seed: int
) -> tuple[Network, dict[str, float], np.ndarray, np.ndarray]:
    """Network, true params, inputs u and observations y from a config entry with
    keys n_zones, edges, solar, params (see configs/*.yaml)."""
    net = parse_network(spec["n_zones"], spec["edges"], spec["solar"])
    params = {k: float(v) for k, v in spec["params"].items()}
    assert set(params) == set(net.params), set(params) ^ set(net.params)
    u = make_inputs(n_days, net.n_zones, dt, seed)
    _, y = simulate(net, params, u, dt, seed=seed + 1)
    return net, params, u, y
