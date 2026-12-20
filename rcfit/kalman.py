"""Batched Kalman filter for RC networks.

The batch dimension holds independent windows of the same building (and same
parameters), so one pass over time serves many windows at once. Splitting a long
series into overlapping windows (`make_windows`) is what makes long fits fast: the pass
runs over window length, not series length.

Once the Kalman gain is constant (after ~10 steps without missing data) the filter is a
linear recursion x+ = F x + v with fixed F, which `linear_scan` evaluates for all steps
in log2(L) batched operations instead of a Python loop over L steps (same result, ~7x
faster with gradients, see notes/07_speed.md).
"""

import math

import numpy as np
import torch
from torch import Tensor


def make_windows(
    y: np.ndarray, u: np.ndarray, chunk: int | None = None, warmup: int = 0
) -> dict[str, np.ndarray]:
    """Cut a series y (T, m), u (T, q) into windows for the batched filter.

    Window k spans [k*chunk, (k+1)*chunk + warmup). Its first `warmup` steps only settle
    the filter state and get likelihood weight 0, except in window 0 where all steps
    count. Every time step is counted exactly once, so for chunk -> T the result is the
    exact likelihood of the whole series. Rows with any NaN in y are skipped
    (partially observed rows are not supported yet).
    """
    T = len(y)
    if chunk is None or chunk >= T:
        chunk, warmup = T, 0
    n_win = math.ceil((T - warmup) / chunk) if T > warmup else 1
    L = chunk + warmup
    yb = np.zeros((n_win, L, y.shape[1]))
    ub = np.zeros((n_win, L, u.shape[1]))
    w = np.zeros((n_win, L))
    obs = np.ones((n_win, L), dtype=bool)  # padding counts as observed (weight 0), so
    for k in range(n_win):  # all windows share one covariance recursion
        s = k * chunk
        e = min(s + L, T)
        yb[k, : e - s] = y[s:e]
        ub[k, : e - s] = u[s:e]
        obs[k, : e - s] = ~np.isnan(y[s:e]).any(axis=1)
        w[k, (0 if k == 0 else warmup) : e - s] = 1.0
    w = w * obs
    return {"y": yb, "u": ub, "obs": obs, "w": w}


def initial_state(y: np.ndarray, n_states: int, n_zero: int = 0) -> np.ndarray:
    """Per window: zones at their first complete observation, hidden nodes at the mean,
    the last `n_zero` states (disturbances) at 0."""
    x0 = np.zeros((y.shape[0], n_states))
    m = y.shape[2]
    for b in range(y.shape[0]):
        rows = y[b][~np.isnan(y[b]).any(axis=1)]
        first = rows[0] if len(rows) else np.full(m, 20.0)
        x0[b, :m] = first
        x0[b, m : n_states - n_zero] = first.mean()
    return x0


def to_tensors(
    win: dict[str, np.ndarray],
    n_states: int,
    device: str = "cpu",
    dtype=torch.float64,
    n_zero: int = 0,
) -> dict:
    """Window arrays as tensors plus the initial states x0 (see `initial_state`)."""
    t = {k: torch.as_tensor(v, device=device) for k, v in win.items()}
    t["y"] = torch.nan_to_num(t["y"].to(dtype))
    t["u"] = t["u"].to(dtype)
    t["w"] = t["w"].to(dtype)
    t["x0"] = torch.as_tensor(initial_state(win["y"], n_states, n_zero), device=device).to(dtype)
    return t


def steady_tol(dtype: torch.dtype) -> float:
    """Change of P below which it counts as steady: 1e-10 in float64, 1e-5 in float32
    (float32 cannot resolve 1e-10, so P would never count as steady)."""
    return 1e-10 if dtype == torch.float64 else 1e-5


LOOP_STEPS = 64  # time-varying steps done in a loop; beyond this, scans take over


def linear_scan(F: Tensor, v: Tensor) -> Tensor:
    """s_t = F s_{t-1} + v_t (s_{-1} = 0) for all t of v (..., T, n) at once.

    F (..., n, n) is constant in time; its batch dims broadcast against those of v
    without T. Hillis-Steele prefix scan: log2(T) batched steps, each adding the partial
    sums 2^l steps back propagated by F^(2^l). F must be stable (|eig| < 1), as Ad is.
    """
    s, Fp, step = v, F, 1
    T = v.shape[-2]
    while step < T:
        s = s + torch.nn.functional.pad(s[..., :-step, :] @ Fp.transpose(-1, -2), (0, 0, step, 0))
        Fp, step = Fp @ Fp, 2 * step
    return s


def affine_scan(G: Tensor, w: Tensor) -> Tensor:
    """s_t = G_t s_{t-1} + w_t (G_0 unused, s_0 = w_0) for all t at once: `linear_scan`
    with time-varying G (..., Bc, T, n, n); its Bc broadcasts against the windows of
    w (..., B, T, n). Each level also composes the matrices of the partial products."""
    s, Gc, step = w, G, 1
    T = w.shape[-2]
    while step < T:
        s = torch.cat([s[..., :step, :], s[..., step:, :] + (Gc[..., step:, :, :]
                       @ s[..., :-step, :, None])[..., 0]], -2)  # fmt: skip
        Gc = torch.cat([Gc[..., :step, :, :], Gc[..., step:, :, :] @ Gc[..., :-step, :, :]], -3)
        step *= 2
    return s


def _combine(earlier: tuple, later: tuple, eye: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Filtering element of two consecutive stretches (A, C, J), Saerkkae & Garcia-Fernandez
    (2021), eq. for a_i (x) a_j with i earlier."""
    (Ai, Ci, Ji), (Aj, Cj, Jj) = earlier, later
    n = eye.shape[-1]
    X = torch.linalg.solve(eye + Ci @ Jj, torch.cat([Ai.expand_as(Ci), Ci], -1))
    Y = torch.linalg.solve(eye + Jj @ Ci, Jj @ Ai)
    return Aj @ X[..., :n], Aj @ X[..., n:] @ Aj.mT + Cj, Ai.mT @ Y + Ji


def covariance_scan(
    Ad: Tensor, Qd: Tensor, r: Tensor, obs: Tensor, p0: float = 1.0
) -> tuple[Tensor, Tensor, Tensor]:
    """Same as the loop in `covariance_pass` (all L steps, no steady-state shortcut), as a
    parallel prefix scan over the filtering elements (A, C, J) of Saerkkae & Garcia-
    Fernandez (2021, "Temporal parallelization of Bayesian smoothers"): the prefix C at
    step k is the filtered covariance P_k|k. log2(L) batched steps instead of L.
    Without missing data all steps k >= 1 have the same element, and the prefixes are
    built by doubling (prefix k + 2^j = prefix k followed by element^(2^j)): L
    combinations instead of L log2(L)."""
    complete = obs[:, 1:].all(1)
    if bool(complete.any()) and not bool(complete.all()):  # doubling where possible
        parts = [covariance_scan(Ad, Qd, r, obs[c], p0) for c in (complete, ~complete)]
        order = torch.cat([complete.nonzero()[:, 0], (~complete).nonzero()[:, 0]]).argsort()
        dims = (-4, -4, -2)
        return tuple(torch.cat([a, b], d).index_select(d, order)
                     for (a, b), d in zip(zip(*parts, strict=True), dims, strict=True))  # fmt: skip
    m, n = r.shape[-1], Ad.shape[-1]
    Bc, L = obs.shape
    eye = torch.eye(n, dtype=Ad.dtype, device=Ad.device)
    R = torch.diag_embed(r)
    lead = (*Ad.shape[:-2], Bc)
    # element of a step with an observation (k >= 1): predict with Ad, Qd, then update
    S = Qd[..., :m, :m] + R
    Kq = Qd[..., :, :m] @ torch.linalg.inv_ex(S)[0]
    HA = Ad[..., :m, :]
    obs_el = (Ad - Kq @ HA, Qd - Kq @ Qd[..., :m, :], HA.mT @ torch.linalg.solve_ex(S, HA)[0])
    obs_el = tuple(t.unsqueeze(-3).unsqueeze(-3) for t in obs_el)  # (..., 1, 1, n, n)
    # step 0: update of the prior N(x0, p0 I); A = J = 0 makes it absolute
    P0 = p0 * eye
    K0 = P0[:, :m] @ torch.linalg.inv_ex(P0[:m, :m] + R)[0]
    C0 = torch.where(obs[:, 0, None, None], (P0 - K0 @ P0[:m, :]).unsqueeze(-3), P0)
    zero = Ad.new_zeros(*lead, 1, n, n)
    first = (zero, C0.expand(*lead, n, n).unsqueeze(-3), zero)
    if bool(obs[:, 1:].all()):  # constant element: doubling
        pre, pw = first, obs_el
        while pre[1].shape[-3] < L:
            new = _combine(pre, pw, eye)
            pre = tuple(torch.cat([a, b], -3) for a, b in zip(pre, new, strict=True))
            pw = _combine(pw, pw, eye)
        C = pre[1][..., :L, :, :]
    else:  # Hillis-Steele: element t <- (element t - step) followed by element t
        o = obs[:, 1:, None, None]
        no_obs = (Ad, Qd, torch.zeros_like(Ad))  # pure prediction
        el = [torch.where(o, a, b.unsqueeze(-3).unsqueeze(-3))
              for a, b in zip(obs_el, no_obs, strict=True)]  # fmt: skip
        el = [torch.cat([f, e.expand(*lead, L - 1, n, n)], -3)
              for f, e in zip(first, el, strict=True)]  # fmt: skip
        step = 1
        while step < L:
            new = _combine([e[..., :-step, :, :] for e in el], [e[..., step:, :, :] for e in el],
                           eye)  # fmt: skip
            el = [torch.cat([e[..., :step, :, :], q], -3) for e, q in zip(el, new, strict=True)]
            step *= 2
        C = el[1]
    Pf = 0.5 * (C + C.mT)  # filtered covariances P_k|k
    Adw, Qdw = Ad.unsqueeze(-3).unsqueeze(-3), Qd.unsqueeze(-3).unsqueeze(-3)
    Pp = Adw @ Pf[..., :-1, :, :] @ Adw.mT + Qdw  # predicted P_k, k >= 1
    Pp = torch.cat([P0.expand(*lead, n, n).unsqueeze(-3), Pp], -3)
    S = Pp[..., :m, :m] + R.unsqueeze(-3).unsqueeze(-3)
    Sinv = torch.linalg.inv_ex(S)[0]
    o = obs[..., None, None]
    K = torch.where(o, Pp[..., :, :m] @ Sinv, torch.zeros_like(Pp[..., :, :m]))
    return K, Sinv, torch.logdet(S)


@torch.no_grad()
def settles_quickly(
    Ad: Tensor, Qd: Tensor, r: Tensor, obs: Tensor, p0: float = 1.0, tol: float | None = None
) -> Tensor:
    """Per model (leading dims of Ad): does P become steady within LOOP_STEPS steps, i.e.
    would `covariance_pass` take the cheap loop path on its own? (`batch` groups by it.)"""
    m, n = r.shape[-1], Ad.shape[-1]
    tol = steady_tol(Ad.dtype) if tol is None else tol
    rest_observed = torch.flip(torch.cumprod(torch.flip(obs.all(0), [0]).int(), 0), [0]).bool()
    obs = torch.unique(obs, dim=0)
    P = (p0 * torch.eye(n, dtype=Ad.dtype, device=Ad.device)).expand(*Ad.shape[:-2], len(obs), n, n)
    R = torch.diag_embed(r).unsqueeze(-3)
    Adw, Qdw = Ad.unsqueeze(-3), Qd.unsqueeze(-3)
    done = torch.zeros(Ad.shape[:-2], dtype=torch.bool, device=Ad.device)
    for k in range(min(LOOP_STEPS, obs.shape[1])):
        PHt = P[..., :, :m]
        K = torch.where(obs[:, k, None, None], PHt @ torch.linalg.inv_ex(P[..., :m, :m] + R)[0],
                        torch.zeros_like(PHt))  # fmt: skip
        P_upd = P - K @ PHt.mT
        P_next = Adw @ (0.5 * (P_upd + P_upd.mT)) @ Adw.mT + Qdw
        change = (P_next - P).abs().nan_to_num(0.0, 0.0, 0.0).amax((-3, -2, -1))
        if bool(rest_observed[k]):
            done |= change < tol
        P = P_next
    return done


def covariance_pass(
    Ad: Tensor,
    Qd: Tensor,
    r: Tensor,
    obs: Tensor,
    p0: float = 1.0,
    tol: float | None = None,
    max_loop: int | None = None,
) -> tuple[Tensor, Tensor, Tensor, int]:
    """Kalman gains K (..., Bc, L, n, m), inverse innovation covariances (..., Bc, L, m, m),
    their log-determinants (..., Bc, L), and the first step from which K stays constant
    (L if never). Leading dims "..." are those of Ad (none for a single model).

    The covariance recursion does not depend on the data, only on which steps are
    observed. All windows with the same observation pattern share one recursion
    (Bc = 1 when nothing is missing), and once P stops changing the steady-state values
    are reused for the rest of the window. If P is not steady after `max_loop` steps
    (slow modes, missing data), all steps are computed by `covariance_scan` instead.
    """
    m, n = r.shape[-1], Ad.shape[-1]
    tol = steady_tol(Ad.dtype) if tol is None else tol
    same = bool((obs == obs[:1]).all())
    if not same:  # one recursion per distinct pattern, then back to the windows
        pats, inv = torch.unique(obs, dim=0, return_inverse=True)
        if len(pats) < len(obs):
            K, Sinv, logdet, steady = covariance_pass(Ad, Qd, r, pats, p0, tol, max_loop)
            return (K.index_select(-4, inv), Sinv.index_select(-4, inv),
                    logdet.index_select(-2, inv), steady)  # fmt: skip
    obs = obs[:1] if same else obs
    Bc, L = obs.shape
    rest_observed = torch.flip(torch.cumprod(torch.flip(obs.all(0), [0]).int(), 0), [0]).bool()
    Adw, Qdw = Ad.unsqueeze(-3), Qd.unsqueeze(-3)  # broadcast over the Bc patterns
    P = (p0 * torch.eye(n, dtype=Ad.dtype, device=Ad.device)).expand(*Ad.shape[:-2], Bc, n, n)
    R = torch.diag_embed(r).unsqueeze(-3)
    Ks, Sinvs, logdets = [], [], []
    steady = L
    for k in range(L):
        if max_loop is not None and k >= max_loop:
            return (*covariance_scan(Ad, Qd, r, obs, p0), L)
        PHt = P[..., :, :m]
        S = P[..., :m, :m] + R
        Sinv = torch.linalg.inv_ex(S)[0]  # no error: a singular S gives a non-finite NLL
        o = obs[:, k, None, None]
        K = torch.where(o, PHt @ Sinv, torch.zeros_like(PHt))
        Ks.append(K)
        Sinvs.append(Sinv)
        logdets.append(torch.logdet(S))
        P_upd = P - K @ PHt.mT
        P_next = Adw @ (0.5 * (P_upd + P_upd.mT)) @ Adw.mT + Qdw
        change = (P_next - P).detach().abs().nan_to_num(0.0, 0.0, 0.0)  # NaN rows: lost
        if bool(rest_observed[k]) and float(change.max()) < tol:
            rest = L - k - 1
            Ks += [K] * rest
            Sinvs += [Sinv] * rest
            logdets += [logdets[-1]] * rest
            steady = k
            break
        P = P_next
    return torch.stack(Ks, -3), torch.stack(Sinvs, -3), torch.stack(logdets, -1), steady


def kalman_filter(
    Ad: Tensor,
    Bd: Tensor,
    Qd: Tensor,
    r: Tensor,
    data: dict,
    p0: float = 1.0,
    keep_states: bool = False,
    scan: bool = True,
) -> tuple[Tensor, Tensor | None]:
    """Weighted NLL summed over windows; optionally the filtered states (..., B, L, n).

    data: tensors from `to_tensors` (y (B, L, m) with NaN as 0, u, obs, w, x0).
    Ad, Bd, Qd, r may carry leading dims "..." (one model per index, e.g. the candidates
    in `rcfit.batch`); the NLL then has shape "...".
    scan: evaluate the constant-gain part with `linear_scan` (False: step-by-step loop,
    the reference implementation; both give the same result).
    """
    y, w = data["y"], data["w"]
    Bn, L, m = y.shape
    n = Ad.shape[-1]
    lead = Ad.shape[:-2]
    dev = y.device
    Ad, Bd, Qd, r = (t.to(dev) for t in (Ad, Bd, Qd, r))
    max_loop = LOOP_STEPS if scan else None
    K, Sinv, logdet, steady = covariance_pass(Ad, Qd, r, data["obs"], p0, max_loop=max_loop)
    if y.dtype != Ad.dtype:  # mixed precision: covariance in Ad's precision, data pass in y's
        K, Sinv, Ad, Bd = (t.to(y.dtype) for t in (K, Sinv, Ad, Bd))
    drive = data["u"] @ Bd.mT.unsqueeze(-3)  # (..., B, L, n)
    k0 = steady if scan else L
    x = data["x0"].expand(*lead, Bn, n)
    if k0 > LOOP_STEPS and scan:  # long time-varying part: x_{k+1} = F_k x_k + v_k, scanned
        Kt = K[..., :k0, :, :]  # (..., Bc, k0, n, m)
        IKH = torch.eye(n, dtype=Ad.dtype, device=dev) - torch.nn.functional.pad(Kt, (0, n - m))
        Adw = Ad.unsqueeze(-3).unsqueeze(-3)
        v = ((Adw @ Kt) @ y[:, :k0, :, None])[..., 0] + drive[..., :k0, :]
        G = torch.cat([torch.zeros_like(IKH[..., :1, :, :]), Adw @ IKH], -3)
        xs = affine_scan(G, torch.cat([x[..., None, :], v], -2))  # x_0 .. x_k0
        xs, x = xs[..., :-1, :], xs[..., -1, :]
    else:
        xs = []  # predicted states x_k (before the update with y_k)
        for k in range(k0):  # time-varying gain
            xs.append(x)
            innov = y[:, k] - x[..., :m]
            x = (x + (K[..., k, :, :] @ innov[..., None])[..., 0]) @ Ad.mT + drive[..., k, :]
        xs = torch.stack(xs, -2) if xs else y.new_zeros(*lead, Bn, 0, n)
    if k0 < L:  # constant gain Kc: x_{k+1} = Ad (I - Kc H) x_k + Ad Kc y_k + drive_k
        Kc = K[..., k0, :, :]  # (..., Bc, n, m)
        IKH = torch.eye(n, dtype=Ad.dtype, device=dev) - torch.nn.functional.pad(Kc, (0, n - m))
        F = Ad.unsqueeze(-3) @ IKH
        v = y[:, k0 : L - 1] @ (Ad.unsqueeze(-3) @ Kc).mT + drive[..., k0 : L - 1, :]
        v = torch.cat([x[..., None, :], v], -2)  # s_0 = x_k0, so s_t = x_{k0+t}
        xs = torch.cat([xs, linear_scan(F, v)], -2)
    innov = y - xs[..., :m]  # (..., B, L, m)
    mahal = (innov[..., None, :] @ Sinv @ innov[..., None])[..., 0, 0]
    terms = w * 0.5 * (m * math.log(2 * math.pi) + logdet + mahal)
    nll = terms.to(torch.float64).sum((-2, -1))  # summed in float64 also for float32 data
    if not keep_states:
        return nll, None
    return nll, xs + (K @ innov[..., None])[..., 0]


def open_loop(Ad: Tensor, drive: Tensor, xf: Tensor, starts: Tensor, horizon: int) -> Tensor:
    """Forecasts x_{t+h} (..., B, S, H, n) for h = 1..horizon from the filtered states
    xf (..., B, L, n) at t in starts, running the model on drive (..., B, L, n) only.

    Uses x_{t+h} = Ad^h (x_t - z_t) + z_{t+h} with z the pure simulation from z_0 = 0
    (one scan over L), instead of a loop over h.
    """
    z = linear_scan(Ad.unsqueeze(-3), torch.nn.functional.pad(drive[..., :-1, :], (0, 0, 1, 0)))
    pw = Ad.unsqueeze(-3)  # Ad^1 .. Ad^k along dim -3, doubled until k >= horizon
    while pw.shape[-3] < horizon:
        pw = torch.cat([pw, pw @ pw[..., -1:, :, :]], -3)
    pw = pw[..., :horizon, :, :]
    d = xf[..., starts, :] - z[..., starts, :]  # (..., B, S, n)
    steps = starts[:, None] + torch.arange(1, horizon + 1, device=starts.device)
    return torch.einsum("...hij,...bsj->...bshi", pw, d) + z[..., steps, :]
