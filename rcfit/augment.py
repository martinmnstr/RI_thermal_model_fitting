"""Input columns of the augment elements (four, cond, condp, rh, tset, mlp, mlph;
rcfit.models).

`augment_inputs` builds the extra columns of u from time and data; `apply_inputs` turns
the raw cond columns (measured room temperature) into the heat flow H(t) (Ta - T_room),
which depends on the parameters through the softplus, so it is recomputed inside the
loss (differentiable).

cond is linearised: T_room is the measured temperature y_k of the step the input acts
on (x_k -> x_k+1, known at time k), so the model stays linear with a time-varying input.
A k-step forecast from origin s must not use later measurements: there T_room is held at
y_s (the same for the neural conductance mlph; the neural gain mlp only sees exogenous
features: clock, Ta, Ps). `apply_inputs` therefore also returns the forecast inputs u_fc
(cond / mlph columns H(t) Ta(t)) plus "held" terms: a forecast from s adds, per held column c,
hold_k[t, c] * hold_v[s, c] to column hold_col[c] at every step t >= s (cond:
hold_k = -H(t), hold_v = y). Rolling the filter gives the same input at t = s.
"""

import numpy as np
import torch
from torch import Tensor

from rcfit import models
from rcfit.models import (
    CONDP_HC0,
    FOURIER_PERIODS,
    H_SCALE,
    Network,
    mlp_names,
    nn_layers,
)

MAX_XW = 8  # most xw features (models.XW_FEATURES)
# signed parameter types (no log transform in rcfit.fit): four, cond and proxy gains
SIGNED = {
    *(f"f{ab}{P}" for P in FOURIER_PERIODS for ab in "ab"),
    "hc0",
    *(f"h{ab}{P}" for P in FOURIER_PERIODS for ab in "ab"),
    *(f"p{ab}{P}" for P in FOURIER_PERIODS for ab in "ab"),  # condp
    "grh",
    "gts",
    *(f"gx{k}" for k in range(MAX_XW)),  # xw
    "gpg",
    "nn",  # mlp weights (start values: `mlp_init`)
}
# start values: no effect except a small cond conductance (H_SCALE softplus(-3) = 2.4 W/K)
AUGMENT_INIT = {k: 0.0 for k in SIGNED if k != "nn"} | {"hc0": -3.0}
NN_TA, NN_PS = (10.0, 10.0), (0.0, 0.3)  # mlp feature scaling (centre, scale): degC, kW/m2
NN_H_SHIFT = -3.0  # mlph: H = H_SCALE softplus(output - 3), 2.4 W/K at zero output


def hour_of_day(doy: np.ndarray, dt: float) -> np.ndarray:
    """Hour of day at the start of each step, from the day-of-year column (the first
    change of day is midnight; a series without one is assumed to start at midnight)."""
    change = np.flatnonzero(np.diff(doy) != 0)
    k0 = int(change[0]) + 1 if len(change) else 0
    return ((np.arange(len(doy)) - k0) * dt) % 24


def augment_inputs(
    net: Network,
    y: np.ndarray,
    hour: np.ndarray,
    rh: np.ndarray | None = None,
    tset: np.ndarray | None = None,
    ref: slice = slice(None),
    tn: np.ndarray | None = None,
    weather: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Extra input columns (T, len(net.inputs) - 2 - n_zones) in `net.inputs` order.

    y (T, m): measured room temperatures (cond; gaps filled with the last value);
    hour (T,): hour of day; rh, tset (T, m): room humidity and set point, standardised
    with the mean and std of the rows `ref` (e.g. the training window); tn (T,): the
    measured neighbour temperature of "nbr" (gaps filled with the last value); weather
    (xw): arrays Ta [degC], Ps [kW/m2], wind [m/s] of length T.
    """
    cols = []
    for name in net.inputs[2 + net.n_zones :]:
        if name == "Tn":
            cols.append(_fill(np.asarray(tn, dtype=float)))
            continue
        kind, z = name.split("_")
        if kind == "xw":
            cols.append(xw_column(z, hour, weather))
            continue
        if kind == "clk":
            P = int(z[1:])  # the week clock needs the hours since the start
            t = hour if P <= 24 else hour + 24 * np.cumsum(np.diff(hour, prepend=hour[0]) < 0)
            w = 2 * np.pi * t / P
            cols.append(np.sin(w) if z[0] == "s" else np.cos(w))
            continue
        if kind == "nnx":  # house-level mlp feature: room mean of standardised rh / tset
            x = np.column_stack([_fill(np.asarray(c, dtype=float))
                                 for c in {"rh": rh, "tset": tset}[z].T])  # fmt: skip
            sd = np.std(x[ref], axis=0)
            x = (x - np.mean(x[ref], axis=0)) / np.where(sd > 0, sd, 1.0)
            cols.append(x.mean(axis=1))
            continue
        i = int(z[1:])
        if kind == "mlp":  # filled by apply_inputs
            cols.append(np.zeros(len(y)))
            continue
        x = {"cond": y, "condp": y, "mlph": y, "rh": rh, "tset": tset}[kind][:, i]
        x = _fill(np.asarray(x, dtype=float))
        if kind in ("rh", "tset"):
            sd = np.std(x[ref])
            x = (x - np.mean(x[ref])) / (sd if sd > 0 else 1.0)
        cols.append(x)
    return np.column_stack(cols) if cols else np.zeros((len(y), 0))


def xw_column(name: str, hour: np.ndarray, w: dict[str, np.ndarray]) -> np.ndarray:
    """Known weather feature `name` of `XW_FEATURES` (scaled to about unit size)."""
    ta, ps, v = (_fill(np.asarray(w[k], dtype=float)) for k in ("Ta", "Ps", "wind"))
    ang = lambda P, f: f(2 * np.pi * hour / P)  # noqa: E731
    return {"Ps": ps, "Pss24": ps * ang(24, np.sin), "Psc24": ps * ang(24, np.cos),
            "Pss12": ps * ang(12, np.sin), "Psc12": ps * ang(12, np.cos),
            "Ta": (ta - 10) / 10, "windT": (v / 3) * (ta - 21) / 10, "wind": v / 3,
            "one": np.ones_like(ps)}[name]  # fmt: skip


def _fill(x: np.ndarray) -> np.ndarray:
    """Forward fill, then backward fill the leading gap."""
    idx = np.where(np.isfinite(x), np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    x = x[idx]
    ok = np.flatnonzero(np.isfinite(x))
    return np.where(np.isfinite(x), x, x[ok[0]] if len(ok) else 0.0)


def apply_inputs(net: Network, p: dict[str, Tensor], data: dict) -> dict:
    """data with the effective inputs u (cond / mlph columns -> H (Ta - y), mlp columns ->
    q) and, for k-step forecasts, u_fc, hold_k, hold_v, hold_col (module doc). Unchanged
    without cond, mlp and mlph."""
    cz, pz = net.zones_of("cond"), net.zones_of("condp")
    qz, hz = net.zones_of("mlp"), net.zones_of("mlph")
    if not (cz or pz or qz or hz):
        return data
    u = data["u"]
    names = net.inputs
    held, Hs = [], []  # columns held at the forecast origin and their conductances
    if cz or pz:
        clk = [names.index(f"clk_{sc}{P}") for P in FOURIER_PERIODS for sc in "sc"]
        X = torch.cat([torch.ones_like(u[..., :1]), u[..., clk]], -1)
        for kind, zones in (("cond", cz), ("condp", pz)):
            if not zones:
                continue
            coef = torch.stack([_cond_coef(kind, net.node(i), p) for i in zones]).to(u.dtype)
            Hs.append(H_SCALE * torch.nn.functional.softplus(X @ coef.mT))  # (..., L, n) kW/K
            held += [names.index(f"{kind}_{net.node(i)}") for i in zones]
    if qz or hz:
        q, Hn = mlp_outputs(net, p, u)
        if qz:
            idx = torch.tensor([names.index(f"mlp_{net.node(i)}") for i in qz], device=u.device)
            u = u.index_copy(-1, idx, q)
        Hs.append(Hn)
        held += [names.index(f"mlph_{net.node(i)}") for i in hz]
    if not held:
        return {**data, "u": u}
    H = torch.cat(Hs, -1)
    ta, yv = u[..., :1], u[..., held]
    idx = torch.tensor(held, device=u.device)
    return {
        **data,
        "u": u.index_copy(-1, idx, H * (ta - yv)),
        "u_fc": u.index_copy(-1, idx, H * ta),
        "hold_k": -H,
        "hold_v": yv,
        "hold_col": held,
    }


def _cond_coef(kind: str, z: str, p: dict[str, Tensor]) -> Tensor:
    """[offset, a24, b24, a12, b12] of the softplus argument of cond / condp in zone z."""
    if kind == "cond":
        return torch.stack(
            [p[f"hc0_{z}"], *(p[f"h{ab}{P}_{z}"] for P in FOURIER_PERIODS for ab in "ab")]
        )
    four = [p[f"p{ab}{P}_{z}"] for P in FOURIER_PERIODS for ab in "ab"]
    return torch.stack([four[0].new_tensor(CONDP_HC0), *four])


def mlp_outputs(net: Network, p: dict[str, Tensor], u: Tensor) -> tuple[Tensor, Tensor]:
    """Gain q [kW] (..., L, n_mlp) and conductance H [kW/K] (..., L, n_mlph) of the mlp
    element: tanh MLP (`nn_layers()`) of the features `models.NN_FEATURES` (default:
    clock columns of u 24 / 12 h and week, Ta and Ps, scaled)."""
    names = net.inputs

    def cols(*c: str) -> Tensor:
        return u[..., [names.index(k) for k in c]]

    feats = {
        "day": lambda: cols(*(f"clk_{sc}{P}" for P in FOURIER_PERIODS for sc in "sc")),
        "week": lambda: cols("clk_s168", "clk_c168"),
        "Ta": lambda: (u[..., :1] - NN_TA[0]) / NN_TA[1],
        "Ps": lambda: (u[..., 1:2] - NN_PS[0]) / NN_PS[1],
        "rh": lambda: cols("nnx_rh"),
        "tset": lambda: cols("nnx_tset"),
    }
    x = torch.cat([feats[f]() for f in models.NN_FEATURES], -1)
    nq, nh = len(net.zones_of("mlp")), len(net.zones_of("mlph"))
    sizes = (*nn_layers(), nq + nh)
    for k, (a, b) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        W = torch.stack([p[f"nn_w{k}_{i}_{j}"] for i in range(a) for j in range(b)])
        bias = torch.stack([p[f"nn_b{k}_{j}"] for j in range(b)])
        x = x @ W.reshape(a, b).to(u.dtype) + bias.to(u.dtype)
        if k < len(sizes) - 2:
            x = torch.tanh(x)
    return x[..., :nq], H_SCALE * torch.nn.functional.softplus(x[..., nq:] + NN_H_SHIFT)


def mlp_init(net: Network, seed: int = 0) -> dict[str, float]:
    """Start weights of the mlp element: hidden layers N(0, 1 / fan_in), output layer 0
    (no effect at the start; H = 2.4 W/K as cond)."""
    n_out = len(net.zones_of("mlp")) + len(net.zones_of("mlph"))
    if not n_out:
        return {}
    rng = np.random.default_rng(seed)
    out = {}
    layers = nn_layers()
    last = len(layers) - 1
    for name in mlp_names(n_out):
        k = int(name.split("_")[1][1:])
        fan_in = layers[k]
        hidden_w = name.startswith("nn_w") and k < last
        out[name] = float(rng.normal(0, fan_in**-0.5)) if hidden_w else 0.0
    return out


def conductance(
    net: Network, params: dict[str, float], hour: np.ndarray, kind: str = "cond"
) -> np.ndarray:
    """H_z(t) [kW/K] (T, n) of the `kind` ("cond" | "condp") zones for given params
    (diagnostics)."""
    out = []
    for i in net.zones_of(kind):
        z = net.node(i)
        a0, h = (params[f"hc0_{z}"], "h") if kind == "cond" else (CONDP_HC0, "p")
        x = a0 + sum(
            params[f"{h}a{P}_{z}"] * np.sin(2 * np.pi * hour / P)
            + params[f"{h}b{P}_{z}"] * np.cos(2 * np.pi * hour / P)
            for P in FOURIER_PERIODS
        )
        out.append(H_SCALE * np.logaddexp(0.0, x))
    return np.column_stack(out) if out else np.zeros((len(hour), 0))
