"""Maximum-likelihood fitting of RC networks (Kalman filter + PyTorch autograd + L-BFGS)."""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from rcfit.augment import SIGNED, apply_inputs
from rcfit.kalman import kalman_filter, make_windows, open_loop, to_tensors
from rcfit.models import FOURIER_PERIODS, OSC_PERIODS, PHYSICAL, Network, discrete_system, system

TRACE_ITERS = (5, 10, 20, 50, 100, 200, 300)  # L-BFGS iterations at which the loss is logged


@dataclass
class FitResult:
    params: dict[str, float]
    nll: float
    n_obs: int
    n_params: int
    converged: bool
    seconds: float
    n_evals: int
    loss: float = math.nan  # final value of the fitted objective (nll per obs or kstep MSE)
    at_bound: list[str] = field(default_factory=list)  # parameters within 5% of a bound
    n_iter: int = 0  # L-BFGS iterations used
    # lowest loss seen up to iteration k, for k in TRACE_ITERS (final loss if the fit stopped
    # earlier); for early-stopping studies. Batched float32 fits log float32 losses.
    loss_at_iter: dict[int, float] = field(default_factory=dict)
    # parameters with the lowest loss up to iteration k (only with keep_iter_params)
    params_at_iter: dict[int, dict[str, float]] = field(default_factory=dict)


def nll(
    net: Network,
    params: dict[str, float],
    y: np.ndarray,
    u: np.ndarray,
    dt: float,
    chunk: int | None = None,
    warmup: int = 0,
) -> float:
    """Negative log-likelihood of a series for given parameters (no gradient)."""
    data = to_tensors(make_windows(y, u, chunk, warmup), net.n_states, n_zero=net.n_disturb)
    p = {k: torch.tensor(v, dtype=torch.float64) for k, v in params.items()}
    with torch.no_grad():
        return float(kalman_filter(*discrete_system(net, p, dt), apply_inputs(net, p, data))[0])


# Generic box bounds per parameter type (same for every building and model; units as in
# rcfit.models). Deliberately wide: they only exclude degenerate solutions such as
# C ~ 1e9, R ~ 1e-9, not physically unusual buildings.
WIDE_BOUNDS = {
    "C": (1e-3, 1e4),  # kWh/K
    "R": (1e-3, 1e4),  # K/kW (UA 0.1 W/K .. 1 MW/K)
    "Aw": (1e-4, 1e3),  # m2
    "sigma": (1e-5, 10.0),  # K/sqrt(h)
    "e": (1e-4, 10.0),  # K
    "sd": (1e-4, 10.0),  # kW/sqrt(h), random-walk disturbance
    "tau": (0.1, 100.0),  # h, decay time of the ou disturbance
    "sou": (1e-4, 10.0),  # kW/sqrt(h), ou disturbance
    "lam": (1e-3, 2.0),  # 1/h, oscillator damping (coherence time 0.5 h .. 1000 h)
    "go": (1e-4, 10.0),  # kW, oscillator gain per zone
    "Rn": (1e-3, 1e4),  # K/kW, to the measured neighbour temperature (augment "nbr")
    # signed (rcfit.augment.SIGNED, box in linear scale): four [kW], cond softplus
    # arguments [-], proxy gains [kW per std]
    **{k: (-5.0, 5.0) for k in SIGNED if k[0] in "fg"},
    **{k: (-10.0, 10.0) for k in SIGNED if k[0] in "hp"},  # cond, condp
    "nn": (-10.0, 10.0),  # mlp weights and biases
    "gpg": (-0.9, 5.0),  # pg: extra share of Ph into the air node
}


def _bounds_for(net: Network, bounds: str | dict | None) -> list[tuple[float, float]] | None:
    if bounds is None:
        return None
    table = WIDE_BOUNDS if bounds == "wide" else bounds
    return [table[k.split("_")[0]] for k in net.params]


def ua_reference(y: np.ndarray, u: np.ndarray, day: np.ndarray) -> float:
    """Envelope conductance [W/K] from the energy balance of a window as a real building has
    it: daily means of the heating power = UA (T_in - Ta) - Ag Ps (no internal gains, no
    storage: biased low where gains are large). y (T, m), u = [Ta, Ps, Ph...], day (T,)."""
    import pandas as pd

    daily = lambda x: pd.Series(x).groupby(day).mean().to_numpy()  # noqa: E731
    ph, ps = daily(u[:, 2 : 2 + y.shape[1]].sum(1)), daily(u[:, 1])
    dT = daily(np.nanmean(y, 1) - u[:, 0])
    k = np.linalg.lstsq(np.column_stack([dT, -ps]), ph, rcond=None)[0]
    if k[1] < 0 or k[0] <= 0:
        k = np.linalg.lstsq(dT[:, None], ph, rcond=None)[0]
    return float(max(1000 * k[0], 20.0))


def ua_prior_penalty(net: Network, ua_ref: float, lam: float, sigma: float = 0.7):
    """Penalty lam (log(UA_ss / ua_ref) / sigma)^2 on the steady-state conductance of the RC
    network (1 kW spread over the rooms / mean zone temperature rise): a wide prior from the
    energy balance (sigma 0.7 = a factor 2)."""
    n, m = net.n_nodes, net.n_zones
    zone = [net.heat_node(i) for i in range(m)]

    def penalty(p: dict[str, torch.Tensor]) -> torch.Tensor:
        A, Bm, _ = system(net, p)
        x = torch.linalg.solve(-A[:n, :n], Bm[:n, 2 : 2 + m].sum(1) / m)
        return lam * (torch.log(1000.0 / x[zone].mean() / ua_ref) / sigma) ** 2

    return penalty


def element_free(net: Network) -> list[str]:
    """Parameter names without the physical RC parameters (`PHYSICAL`: C, R, Aw): with
    `fit_ml(free=...)` only the elements and the noise are fitted, the structure keeps
    its start values."""
    return [k for k in net.params if k.split("_")[0] not in PHYSICAL]


ELEMENT_KINDS = ("four", "cond", "condp", "rh", "tset", "mlp", "mlph", "rw", "ou", "osc")


def element_power(
    net: Network, p: dict[str, torch.Tensor], data: dict, kinds: tuple[str, ...] = ELEMENT_KINDS
) -> torch.Tensor:
    """Sum over elements and rooms of the mean squared element heat flow [kW^2], the
    magnitude penalty of `fit_ml(l2_elements=...)`. data: after `apply_inputs`.
    four: time mean of q^2 (sum of the squared Fourier gains / 2); cond, condp, mlp,
    mlph: mean of the squared input column (H (Ta - T), q) over all window steps; rh,
    tset: gain^2 (inputs have std 1); osc: go^2 (states have variance 1); ou:
    sou^2 tau / 2 (stationary variance); rw (not stationary): sd^2 * 24, the variance a
    random walk gains in one day."""
    terms = []
    names = net.inputs
    for kind in kinds:
        for i in net.zones_of(kind):
            z = net.node(i)
            if kind == "four":
                terms += [0.5 * p[f"f{ab}{P}_{z}"] ** 2 for P in FOURIER_PERIODS for ab in "ab"]
            elif kind in ("cond", "condp", "mlp", "mlph"):
                terms.append(data["u"][..., names.index(f"{kind}_{z}")].square().mean())
            elif kind in ("rh", "tset"):
                terms.append(p[f"{'grh' if kind == 'rh' else 'gts'}_{z}"] ** 2)
            elif kind == "osc":
                terms += [p[f"go_o{P}_{z}"] ** 2 for P in OSC_PERIODS]
            elif kind == "ou":
                terms.append(p[f"sou_{z}"] ** 2 * p["tau_ou"] / 2)
            elif kind == "rw":
                terms.append(p[f"sd_{z}"] ** 2 * 24)
    return torch.stack(terms).sum() if terms else torch.zeros((), dtype=torch.float64)


def kstep_loss(
    Ad: torch.Tensor,
    Bd: torch.Tensor,
    Qd: torch.Tensor,
    r: torch.Tensor,
    data: dict,
    horizon: int,
    stride: int,
    warmup: int,
    weighting: str = "equal",
    scan: bool = True,
) -> torch.Tensor:
    """Mean squared error of open-loop forecasts 1..horizon steps ahead (all zones).

    The Kalman filter gives the state at each start (every `stride` steps after the
    window's warm-up); from there the model runs on the measured inputs without further
    temperature data, as in MPC. Steps without a scored observation are left out.
    weighting: "equal" (every horizon h counts the same) or "inv_h" (weight 1/h, so each
    doubling of the horizon gets the same total weight: short and long horizons balance).
    Leading dims of Ad etc. (candidates, `rcfit.batch`) give one loss per index.
    scan: vectorised forecasts (`kalman.open_loop`); False: loop over h (reference).
    Inputs held at the forecast origin (cond, `rcfit.augment`) come from data["u_fc"],
    data["hold_*"] (single model only).
    """
    _, xf = kalman_filter(Ad, Bd, Qd, r, data, keep_states=True, scan=scan)
    y, w = data["y"], data["w"]
    Ad, Bd = Ad.to(y.dtype), Bd.to(y.dtype)  # mixed precision: forecasts in the data's
    L, m = y.shape[1], y.shape[2]
    starts = torch.arange(warmup, L - horizon, stride, device=y.device)
    drive = data.get("u_fc", data["u"]) @ Bd.mT.unsqueeze(-3)
    hold = list(enumerate(data.get("hold_col", ())))
    assert not hold or Ad.ndim == 2, "held inputs need a single model"
    h = torch.arange(1, horizon + 1, dtype=y.dtype, device=y.device)
    wh = 1.0 / h if weighting == "inv_h" else torch.ones_like(h)
    if scan:
        x = open_loop(Ad, drive, xf, starts, horizon)  # (..., B, S, H, n)
        for c, col in hold:  # response to hold_k * Bd[:, col] from 0, scaled by hold_v
            dh = data["hold_k"][..., c, None] * Bd[:, col]
            resp = open_loop(Ad, dh, torch.zeros_like(dh), starts, horizon)
            x = x + data["hold_v"][:, starts, c][..., None, None] * resp
        x = x[..., :m]  # (..., B, S, H, m)
        steps = starts[:, None] + torch.arange(1, horizon + 1, device=y.device)
        mask = w[:, steps]  # (B, S, H)
        sq = ((x - y[:, steps]) ** 2).sum(-1) * mask
        mse_h = sq.sum((-3, -2)) / (mask.sum((0, 1)) * m)  # (..., H)
        return (wh * mse_h).sum(-1) / wh.sum()
    x = xf[:, starts]
    total = torch.zeros((), dtype=y.dtype, device=y.device)
    for k in range(horizon):
        x = x @ Ad.T + drive[:, starts + k]
        for c, col in hold:
            kv = data["hold_k"][:, starts + k, c] * data["hold_v"][:, starts, c]
            x = x + kv[..., None] * Bd[:, col]
        mask = w[:, starts + k + 1]
        mse_h = (((x[..., :m] - y[:, starts + k + 1]) ** 2).sum(-1) * mask).sum() / (mask.sum() * m)
        total = total + wh[k] * mse_h
    return total / wh.sum()


def fit_ml(
    net: Network,
    y: np.ndarray,
    u: np.ndarray,
    init: dict[str, float],
    dt: float = 0.25,
    chunk: int | None = None,
    warmup: int = 0,
    max_iter: int = 200,
    device: str = "cpu",
    trace: list | None = None,
    bounds: str | dict | None = None,
    loss: str = "nll",
    kstep_horizon: int = 96,
    kstep_stride: int = 4,
    free: list[str] | None = None,
    scan: bool = True,
    keep_iter_params: bool = False,
    l2: float = 0.0,
    l2_elements: float = 0.0,
    l2_kinds: tuple[str, ...] | list[str] = ELEMENT_KINDS,
    penalty: Callable[[dict[str, torch.Tensor]], torch.Tensor] | None = None,
    ua_prior: tuple[float, float] | None = None,
    aw_max: float | None = None,
) -> FitResult:
    """Fit all parameters of `net` to y (T, n_zones), u (T, len(net.inputs)).

    chunk/warmup (in steps) split the series into overlapping windows that are filtered
    in parallel (see `kalman.make_windows`); None fits the full series in one pass.
    loss: "nll" = maximum likelihood (one-step innovations, NLL per observation),
    "kstep" = mean squared error of 1..kstep_horizon step forecasts (`kstep_loss`), or
    "kstep_w" = the same with weight 1/h per horizon.
    bounds: None (free log-parameters), "wide" (`WIDE_BOUNDS`) or {type: (lo, hi)};
    bounded parameters are optimised as log p = log lo + (log hi - log lo) sigmoid(theta).
    free: names of the parameters to optimise; the others stay at `init` (None = all;
    `element_free(net)` freezes the physical RC parameters).
    scan: vectorised filter (see `kalman`); False = step-by-step reference loop.
    l2: weight decay, adds l2 * sum of squared mlp weights nn_w* to the objective.
    l2_elements: magnitude penalty, adds l2_elements * `element_power` (mean squared heat
    flow [kW^2] of the elements of the kinds `l2_kinds`) to the objective.
    penalty: extra term of the objective, a function of the parameter dict (e.g. a prior on
    derived physical quantities; see scripts/explore_22_ideas.py).
    ua_prior: (UA_ref [W/K], weight) adds `ua_prior_penalty` (see `ua_reference`).
    aw_max: with bounds "wide", upper bound of every solar aperture Aw [m2].
    trace: if a list is given, every loss evaluation appends
    {"eval", "seconds", "loss", **params} (for plots of the optimisation).
    """
    t0 = time.time()
    if y.ndim == 1:
        y = y[:, None]
    win = make_windows(y, u, chunk, warmup)
    data = to_tensors(win, net.n_states, device, n_zero=net.n_disturb)
    n_obs = int(data["w"].sum()) * net.n_zones
    names = [k for k in net.params if free is None or k in free]
    fixed = {k: torch.tensor(init[k], dtype=torch.float64) for k in net.params if k not in names}
    if aw_max is not None and bounds == "wide":
        bounds = WIDE_BOUNDS | {"Aw": (WIDE_BOUNDS["Aw"][0], aw_max)}
    if ua_prior is not None:
        penalty = ua_prior_penalty(net, *ua_prior)
    full_box = _bounds_for(net, bounds)
    box = (
        None
        if full_box is None
        else [b for k, b in zip(net.params, full_box, strict=True) if k in names]
    )
    # positive parameters in log scale, signed ones (rcfit.augment.SIGNED) linear
    signed = [k.split("_")[0] in SIGNED for k in names]
    sgn = torch.tensor(signed, dtype=torch.bool)
    tf = [(lambda v: v) if sg else math.log for sg in signed]
    if box is None:
        theta0 = [f(init[k]) for f, k in zip(tf, names, strict=True)]
    else:
        lo = torch.tensor([f(a) for f, (a, _) in zip(tf, box, strict=True)], dtype=torch.float64)
        span = torch.tensor(
            [f(b) - f(a) for f, (a, b) in zip(tf, box, strict=True)], dtype=torch.float64
        )
        frac = [
            min(max((f(init[k]) - f(a)) / (f(b) - f(a)), 1e-3), 1 - 1e-3)
            for f, k, (a, b) in zip(tf, names, box, strict=True)
        ]
        theta0 = [math.log(f / (1 - f)) for f in frac]
    theta = torch.tensor(theta0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [theta], max_iter=max_iter, line_search_fn="strong_wolfe", tolerance_grad=1e-6
    )

    def unpack(th: torch.Tensor = theta) -> dict[str, torch.Tensor]:
        val = th if box is None else lo + span * torch.sigmoid(th)
        val = torch.where(sgn, val, torch.exp(torch.where(sgn, 0.0, val)))
        p = {**fixed, **dict(zip(names, val, strict=True))}
        return {k: p[k] for k in net.params}

    decay = [k for k in names if k.startswith("nn_w")] if l2 else []

    def objective() -> torch.Tensor:
        p = unpack()
        sysd, dat = discrete_system(net, p, dt), apply_inputs(net, p, data)
        if loss == "nll":
            value = kalman_filter(*sysd, dat, scan=scan)[0] / n_obs
        elif loss in ("kstep", "kstep_w"):
            weighting = "inv_h" if loss == "kstep_w" else "equal"
            value = kstep_loss(*sysd, dat, kstep_horizon, kstep_stride, warmup, weighting, scan)
        else:
            raise ValueError(f"loss must be 'nll', 'kstep' or 'kstep_w', got {loss!r}")
        if decay:
            value = value + l2 * torch.stack([p[k] for k in decay]).square().sum()
        if l2_elements:
            value = value + l2_elements * element_power(net, p, dat, tuple(l2_kinds))
        if penalty is not None:
            value = value + penalty(p)
        return value

    seen: dict[int, float] = {}  # iteration -> lowest loss evaluated during it
    best = {"loss": math.inf, "theta": theta.detach().clone()}  # for keep_iter_params
    snaps: dict[int, torch.Tensor] = {}

    def closure() -> torch.Tensor:
        opt.zero_grad()
        value = objective()
        if not torch.isfinite(value):  # e.g. non-PD covariance far from the optimum
            value = torch.tensor(1e6, dtype=torch.float64, requires_grad=True)
        value.backward()
        it = opt.state[theta].get("n_iter", 0)
        v = float(value.detach())
        seen[it] = min(seen.get(it, math.inf), v)
        if keep_iter_params:
            for k in TRACE_ITERS:
                if k not in snaps and it > k:  # iteration k is over
                    snaps[k] = best["theta"].clone()
            if v < best["loss"]:
                best.update(loss=v, theta=theta.detach().clone())
        if trace is not None:
            with torch.no_grad():
                pars = {k: float(v) for k, v in unpack().items()}
            trace.append(
                {
                    "eval": len(trace),
                    "seconds": time.time() - t0,
                    "loss": float(value.detach()),
                    **pars,
                }
            )
        return value

    try:
        opt.step(closure)
    except torch.linalg.LinAlgError:
        pass  # keep the last parameters; reported as not converged below
    state = opt.state[theta]
    with torch.no_grad():
        params = {k: float(v) for k, v in unpack().items()}
        try:
            pf = unpack()
            dat = apply_inputs(net, pf, data)
            total = float(kalman_filter(*discrete_system(net, pf, dt), dat, scan=scan)[0])
            final = float(objective())
        except torch.linalg.LinAlgError:
            total = final = math.inf
    at_bound = (
        []
        if box is None
        else [
            k
            for k, sg, (a, b) in zip(names, signed, box, strict=True)
            if (
                min(params[k] - a, b - params[k]) < 0.01 * (b - a)
                if sg
                else min(params[k] / a, b / params[k]) < 1.05
            )
        ]
    )
    return FitResult(
        params=params,
        nll=total,
        n_obs=n_obs,
        n_params=len(names),
        converged=state.get("n_iter", max_iter) < max_iter and math.isfinite(total),
        seconds=time.time() - t0,
        n_evals=state.get("func_evals", 0),
        loss=final,
        at_bound=at_bound,
        n_iter=state.get("n_iter", 0),
        loss_at_iter={
            k: min([v for i, v in seen.items() if i <= k], default=math.nan) for k in TRACE_ITERS
        },
        params_at_iter={
            k: {n: float(x) for n, x in unpack(snaps.get(k, best["theta"])).items()}
            for k in TRACE_ITERS
        }
        if keep_iter_params
        else {},
    )


def loss_value(
    net: Network,
    params: dict[str, float],
    y: np.ndarray,
    u: np.ndarray,
    dt: float,
    loss: str,
    warmup: int = 0,
    kstep_horizon: int = 96,
    kstep_stride: int = 8,
) -> float:
    """Value of a fitting objective for fixed parameters on (y, u), e.g. validation data.

    nll: NLL per observation after the first `warmup` steps; kstep / kstep_w: forecast MSE
    from starts after `warmup` (one window, the filter runs from the first step).
    """
    if y.ndim == 1:
        y = y[:, None]
    p = {k: torch.tensor(v, dtype=torch.float64) for k, v in params.items()}
    with torch.no_grad():
        sysd = discrete_system(net, p, dt)
        if loss == "nll":
            win = make_windows(y, u)
            win["w"][:, :warmup] = 0.0
            data = apply_inputs(net, p, to_tensors(win, net.n_states, n_zero=net.n_disturb))
            return float(kalman_filter(*sysd, data)[0]) / max(
                float(data["w"].sum()) * net.n_zones, 1
            )
        data = to_tensors(make_windows(y, u), net.n_states, n_zero=net.n_disturb)
        data = apply_inputs(net, p, data)
        weighting = "inv_h" if loss == "kstep_w" else "equal"
        return float(kstep_loss(*sysd, data, kstep_horizon, kstep_stride, warmup, weighting))
