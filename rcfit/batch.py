"""Fit many candidate networks of one building at once (batched over candidates).

All candidates of a search step are padded to the same number of states N and parameters
P and fitted together: one filter pass per evaluation serves every candidate (leading dim
of Ad etc. in `kalman`). That is what makes the GPU useful; a single candidate is far too
small for it. Padded states have no edges, noise or observation, so they do not change
any candidate's likelihood; padded parameters get no gradient.

Optimiser: L-BFGS per candidate (own history and strong Wolfe line search), vectorised
over candidates; each evaluation only computes the candidates still running. Results are
close to, not identical with, `fit.fit_ml` (torch L-BFGS).
"""

import math
import time
from dataclasses import dataclass, fields

import torch
from torch import Tensor

from rcfit.fit import TRACE_ITERS, WIDE_BOUNDS, FitResult, kstep_loss
from rcfit.kalman import kalman_filter, make_windows, settles_quickly, to_tensors
from rcfit.models import AMB, Network, discretize


@dataclass
class Layout:
    """Where each candidate's parameters go, as padded index tensors (C, ...) into the
    extended parameter vector [p_0 .. p_{P-1}, 1, 0] (index P = one, P + 1 = zero)."""

    cap: Tensor  # (C, N) C of each node (padding: one)
    sigma: Tensor  # (C, N) diffusion of each node (padding: zero)
    e: Tensor  # (C, m) observation noise per zone
    edge_p: Tensor  # (C, E) resistance of each edge (padding: one)
    edge_a: Tensor  # (C, E) nodes of each edge; ambient and padding: N
    edge_b: Tensor
    edge_on: Tensor  # (C, E) 1.0 for real edges, 0.0 for padding
    solar: Tensor  # (C, N) Aw of each node (no solar gain: zero)
    heat: Tensor  # (C, N, m) 1.0 where zone i's heating enters

    def select(self, idx: Tensor) -> "Layout":
        return Layout(*(getattr(self, f.name)[idx] for f in fields(self)))


def make_layout(nets: list[Network], device: str = "cpu") -> Layout:
    if any(net.disturb or net.augment for net in nets):
        raise NotImplementedError("batched fits with disturbance states or input elements")
    N = max(net.n_states for net in nets)
    E = max(len(net.edges) for net in nets)
    P = max(len(net.params) for net in nets)
    m = nets[0].n_zones
    ONE, ZERO = P, P + 1
    C = len(nets)
    cap, sigma, solar = torch.full((C, N), ONE), torch.full((C, N), ZERO), torch.full((C, N), ZERO)
    e = torch.zeros(C, m, dtype=torch.long)
    edge_p, edge_a, edge_b = torch.full((C, E), ONE), torch.full((C, E), N), torch.full((C, E), N)
    edge_on = torch.zeros(C, E, dtype=torch.float64)
    heat = torch.zeros(C, N, m, dtype=torch.float64)
    for c, net in enumerate(nets):
        assert net.n_zones == m, "all candidates must have the same zones"
        idx = {k: i for i, k in enumerate(net.params)}
        for k in range(net.n_states):
            cap[c, k] = idx[f"C_{net.node(k)}"]
            sigma[c, k] = idx[f"sigma_{net.node(k)}"]
        for k in net.solar:
            solar[c, k] = idx[f"Aw_{net.node(k)}"]
        for i in range(m):
            e[c, i] = idx[f"e_{net.node(i)}"]
            heat[c, net.heat_node(i), i] = 1.0
        for j, (a, b) in enumerate(net.edges):
            edge_p[c, j] = idx[net.edge_name((a, b))]
            edge_a[c, j], edge_b[c, j] = a, (N if b == AMB else b)
            edge_on[c, j] = 1.0
    t = Layout(cap, sigma, e, edge_p, edge_a, edge_b, edge_on, solar, heat)
    return Layout(*(getattr(t, f.name).to(device) for f in fields(t)))


def discrete_systems(lay: Layout, p: Tensor, dt: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Ad (C, N, N), Bd (C, N, q), Qd (C, N, N), r (C, m) from parameters p (C, P);
    batched version of `models.system` + `models.discrete_system`."""
    C, N = lay.cap.shape
    pe = torch.cat([p, torch.ones_like(p[:, :1]), torch.zeros_like(p[:, :1])], 1)
    cap = pe.gather(1, lay.cap)
    g = lay.edge_on.to(p.dtype) / pe.gather(1, lay.edge_p)
    cidx = torch.arange(C, device=p.device)[:, None].expand_as(lay.edge_a)
    G = p.new_zeros(C, N + 1, N + 1)  # node N = ambient
    G = G.index_put((cidx, lay.edge_a, lay.edge_b), g, accumulate=True)
    G = G.index_put((cidx, lay.edge_b, lay.edge_a), g, accumulate=True)
    g_amb, G = G[:, :N, N], G[:, :N, :N]
    A = (G - torch.diag_embed(G.sum(-1) + g_amb)) / cap[..., None]
    B = torch.cat([g_amb[..., None], pe.gather(1, lay.solar)[..., None], lay.heat.to(p.dtype)], -1)
    Ad, Bd, Qd = discretize(A, B / cap[..., None], pe.gather(1, lay.sigma), dt)
    return Ad, Bd, Qd, pe.gather(1, lay.e) ** 2


def _cubic_min(x1, f1, g1, x2, f2, g2, lo: Tensor, hi: Tensor) -> Tensor:
    """Minimiser of the cubic through (x1, f1, g1), (x2, f2, g2), clamped to [lo, hi];
    the midpoint where there is none (vectorised version of torch's L-BFGS helper)."""
    d1 = g1 + g2 - 3 * (f1 - f2) / (x1 - x2)
    d2sq = d1**2 - g1 * g2
    d2 = d2sq.clamp(min=0).sqrt()
    t = x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2 * d2))
    ok = (d2sq >= 0) & torch.isfinite(t)
    return torch.where(ok, torch.minimum(torch.maximum(t, lo), hi), (lo + hi) / 2)


def _strong_wolfe(value_and_grad, x, f0, g0, d, gd0, idx, c1, c2, max_ls):
    """Strong Wolfe line search for each row (Nocedal & Wright alg. 3.5 / 3.6: bracket by
    extrapolation, then zoom with cubic interpolation), all rows evaluated together.

    Returns step t, loss and gradient at x + t d, accepted (bool) and evaluations per row.
    If the search runs out of evaluations, the best point with sufficient decrease found
    so far is accepted; rows without one fail (accepted False).
    """
    n = len(idx)
    t = torch.ones_like(f0)
    phase = torch.zeros(n, dtype=torch.long, device=x.device)  # 0 bracket, 1 zoom, 2 done
    prev_t, prev_f, prev_gd = torch.zeros_like(f0), f0.clone(), gd0.clone()
    lo_t, lo_f, lo_gd, hi_t, hi_f, hi_gd = (torch.zeros_like(f0) for _ in range(6))
    best_t, best_f, best_g = torch.zeros_like(f0), f0.clone(), g0.clone()
    f_new, g_new = f0.clone(), g0.clone()
    evals = torch.zeros(n, dtype=torch.long, device=x.device)
    for k in range(max_ls):
        pend = (phase < 2).nonzero()[:, 0]
        if len(pend) == 0:
            break
        ft, gt = value_and_grad(x[pend] + t[pend, None] * d[pend], idx[pend])
        evals[pend] += 1
        fin = torch.isfinite(ft)
        ft = torch.where(fin, ft, torch.full_like(ft, math.inf))
        gdt = torch.where(fin, (gt * d[pend]).sum(1), torch.zeros_like(ft))
        tp, f0p, gd0p = t[pend], f0[pend], gd0[pend]
        armijo = ft <= f0p + c1 * tp * gd0p
        curv = gdt.abs() <= -c2 * gd0p
        better = armijo & (ft < best_f[pend])  # fallback point
        best_t[pend] = torch.where(better, tp, best_t[pend])
        best_f[pend] = torch.where(better, ft, best_f[pend])
        best_g[pend[better]] = gt[better]
        # bracketing phase
        br = phase[pend] == 0
        to_hi = br & (~armijo | ((ft >= prev_f[pend]) & (k > 0)))  # [prev, t] brackets
        acc = br & ~to_hi & curv
        to_lo = br & ~to_hi & ~acc & (gdt >= 0)  # [t, prev] brackets
        grow = br & ~to_hi & ~acc & ~to_lo
        # zoom phase
        zm = phase[pend] == 1
        z_hi = zm & (~armijo | (ft >= lo_f[pend]))
        z_acc = zm & ~z_hi & curv
        z_lo = zm & ~z_hi & ~z_acc
        flip = z_lo & (gdt * (hi_t[pend] - lo_t[pend]) >= 0)
        # accepted rows
        a = acc | z_acc
        f_new[pend[a]], g_new[pend[a]] = ft[a], gt[a]
        phase[pend[a]] = 2
        # new brackets: lo / hi as (t, f, gd); zoom with flip: hi <- old lo, then lo <- t
        P = pend
        old_lo = (lo_t[P].clone(), lo_f[P].clone(), lo_gd[P].clone())
        set_lo = to_lo | z_lo
        for lo_v, prev_v, new_v in ((lo_t, prev_t, tp), (lo_f, prev_f, ft), (lo_gd, prev_gd, gdt)):
            lo_v[P] = torch.where(to_hi, prev_v[P], torch.where(set_lo, new_v, lo_v[P]))
        for hi_v, prev_v, new_v, o in ((hi_t, prev_t, tp, old_lo[0]), (hi_f, prev_f, ft, old_lo[1]),
                                       (hi_gd, prev_gd, gdt, old_lo[2])):  # fmt: skip
            v = torch.where(to_hi | z_hi, new_v, torch.where(to_lo, prev_v[P], hi_v[P]))
            hi_v[P] = torch.where(flip, o, v)
        phase[P] = torch.where(to_hi | to_lo, torch.ones_like(phase[P]), phase[P])
        # next trial: extrapolate (cubic in [t + 0.01 (t - prev), 10 t]) or interpolate
        t_ext = _cubic_min(prev_t[P], prev_f[P], prev_gd[P], tp, ft, gdt,
                           tp + 0.01 * (tp - prev_t[P]), 10 * tp)  # fmt: skip
        prev_t[P] = torch.where(grow, tp, prev_t[P])
        prev_f[P] = torch.where(grow, ft, prev_f[P])
        prev_gd[P] = torch.where(grow, gdt, prev_gd[P])
        a_, b_ = torch.minimum(lo_t[P], hi_t[P]), torch.maximum(lo_t[P], hi_t[P])
        lo_safe = torch.where(torch.isfinite(lo_f[P]), lo_f[P], f0[P])
        hi_safe = torch.where(torch.isfinite(hi_f[P]), hi_f[P], f0[P] + 1e10)
        eps = 0.1 * (b_ - a_)
        t_zoom = _cubic_min(lo_t[P], lo_safe, lo_gd[P], hi_t[P], hi_safe, hi_gd[P],
                            a_ + eps, b_ - eps)  # fmt: skip
        t[P] = torch.where(grow, t_ext, torch.where(phase[P] == 1, t_zoom, t[P]))
        tiny = (phase[P] == 1) & ((b_ - a_) * d[P].abs().amax(1) < 1e-12)
        phase[P[tiny]] = 3  # interval collapsed: fall back below
    # out of evaluations or collapsed: best point with sufficient decrease, if any
    rest = phase != 2
    use_best = rest & (best_t > 0)
    f_new[use_best], g_new[use_best] = best_f[use_best], best_g[use_best]
    t_out = torch.where(phase == 2, t, best_t)
    return t_out, f_new, g_new, (phase == 2) | use_best, evals


def lbfgs(
    value_and_grad,
    x0: Tensor,
    max_iter: int = 100,
    history: int = 100,
    tol_grad: float = 1e-6,
    tol_change: float = 1e-9,
    max_ls: int = 25,
    c1: float = 1e-4,
    c2: float = 0.9,
    record: dict | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Minimise each row of x0 (C, P) independently. value_and_grad(x, idx) returns the
    losses (c,) and gradients (c, P) of the candidates idx at x (c, P).

    Returns x, final loss (C,), converged (C,) and number of evaluations (C,).
    Line search: strong Wolfe (`_strong_wolfe`), as torch L-BFGS with "strong_wolfe".
    Stops a row like torch L-BFGS: max |grad| <= tol_grad, change of loss or step
    < tol_change, or max_iter iterations (not converged); a failed line search restarts
    from steepest descent, a second failure in a row stops the row.
    record: if a dict is given, it gets "n_iter" (C,) and, for every k in
    `fit.TRACE_ITERS`, the loss (C,) of each row after iteration k (final loss for rows
    that stopped earlier).
    """
    C, P = x0.shape
    dev = x0.device
    x = x0.clone()
    S, Y = x0.new_zeros(C, history, P), x0.new_zeros(C, history, P)  # newest last
    rho = x0.new_zeros(C, history)
    n_iter = torch.zeros(C, dtype=torch.long, device=dev)
    n_evals = torch.ones(C, dtype=torch.long, device=dev)
    converged = torch.zeros(C, dtype=torch.bool, device=dev)
    all_idx = torch.arange(C, device=dev)
    f, g = value_and_grad(x, all_idx)
    done = ~torch.isfinite(f) | (g.abs().amax(1) <= tol_grad)
    converged |= torch.isfinite(f) & (g.abs().amax(1) <= tol_grad)
    while not bool(done.all()):
        idx = all_idx[~done]
        gi, Si, Yi, ri = g[idx], S[idx], Y[idx], rho[idx]
        # two-loop recursion, all candidates at once (empty history slots have rho = 0)
        q, alpha = gi.clone(), []
        for j in range(history - 1, -1, -1):
            a = ri[:, j] * (Si[:, j] * q).sum(1)
            q = q - a[:, None] * Yi[:, j]
            alpha.append(a)
        sy, yy = (Si[:, -1] * Yi[:, -1]).sum(1), (Yi[:, -1] ** 2).sum(1)
        first = torch.clamp(1 / gi.abs().sum(1), max=1.0)
        gamma = torch.where(ri[:, -1] > 0, sy / yy.clamp(min=1e-300), first)
        r = gamma[:, None] * q
        for j in range(history):
            b = ri[:, j] * (Yi[:, j] * r).sum(1)
            r = r + (alpha[history - 1 - j] - b)[:, None] * Si[:, j]
        d = -r
        gd = (gi * d).sum(1)
        bad = ~(gd < 0)  # not a descent direction: restart from steepest descent
        if bool(bad.any()):
            d = torch.where(bad[:, None], -first[:, None] * gi, d)
            gd = (gi * d).sum(1)
            reset = idx[bad]
            S[reset], Y[reset], rho[reset] = 0.0, 0.0, 0.0
        t, f_new, g_new, accepted, ev = _strong_wolfe(
            value_and_grad, x[idx], f[idx], gi, d, gd, idx, c1, c2, max_ls
        )
        n_evals[idx] += ev
        acc = idx[accepted]
        s = t[accepted, None] * d[accepted]
        yv = g_new[accepted] - g[acc]
        upd = (s * yv).sum(1) > 1e-10
        u_idx = acc[upd]
        S[u_idx] = torch.cat([S[u_idx, 1:], s[upd, None]], 1)
        Y[u_idx] = torch.cat([Y[u_idx, 1:], yv[upd, None]], 1)
        rho[u_idx] = torch.cat([rho[u_idx, 1:], 1 / (s[upd] * yv[upd]).sum(1, keepdim=True)], 1)
        change = (f_new[accepted] - f[acc]).abs()
        x[acc] = x[acc] + s
        f[acc], g[acc] = f_new[accepted], g_new[accepted]
        n_iter[idx] += 1
        if record is not None:
            for k in TRACE_ITERS:
                hit = idx[n_iter[idx] == k]
                record.setdefault(k, torch.full_like(f, math.nan))[hit] = f[hit]
        small = (g[acc].abs().amax(1) <= tol_grad) | (change < tol_change)
        small |= s.abs().amax(1) < tol_change
        converged[acc[small]] = True
        done[acc[small]] = True
        # line search failed: restart from steepest descent, stop if that fails too
        failed = idx[~accepted]
        restart = failed[rho[failed, -1] > 0]
        S[restart], Y[restart], rho[restart] = 0.0, 0.0, 0.0
        done[failed[rho[failed, -1] == 0]] = True
        done |= n_iter >= max_iter
    if record is not None:
        record["n_iter"] = n_iter
        for k in TRACE_ITERS:
            lost = record.setdefault(k, torch.full_like(f, math.nan))
            record[k] = torch.where(torch.isnan(lost), f, lost)
    return x, f, converged & (n_iter < max_iter), n_evals


def fit_many(
    nets: list[Network],
    y,
    u,
    inits: list[dict[str, float]],
    dt: float = 0.25,
    chunk: int | None = None,
    warmup: int = 0,
    max_iter: int = 200,
    device: str = "cpu",
    bounds: str | dict | None = None,
    loss: str = "nll",
    kstep_horizon: int = 96,
    kstep_stride: int = 4,
    batch_size: int | None = None,
    precision: str = "float64",
) -> list[FitResult]:
    """Fit every network in `nets` (same zones, any structure) to y, u, starting from
    inits; same arguments and results as `fit.fit_ml`, one FitResult per network.

    batch_size: fit at most this many networks together (memory), None = all at once.
    precision: of the filter during the fit: "float64", "float32" (much faster on GPUs with
    weak float64 such as the A6000) or "mixed" (covariance recursion in float64, the data
    pass and forecasts in float32); the optimiser state and the reported nll / loss of the
    final parameters are always float64.
    FitResult.seconds is the wall time of the batch divided by its size.
    """
    if batch_size and len(nets) > batch_size:
        kw = dict(
            dt=dt, chunk=chunk, warmup=warmup, max_iter=max_iter, device=device, bounds=bounds,
            loss=loss, kstep_horizon=kstep_horizon, kstep_stride=kstep_stride, precision=precision,
        )  # fmt: skip
        out = []
        for i in range(0, len(nets), batch_size):
            out += fit_many(nets[i : i + batch_size], y, u, inits[i : i + batch_size], **kw)
        return out
    t0 = time.time()
    if y.ndim == 1:
        y = y[:, None]
    C, P = len(nets), max(len(net.params) for net in nets)
    N = max(net.n_states for net in nets)
    win = make_windows(y, u, chunk, warmup)
    data64 = to_tensors(win, N, device)
    sys_dtype = torch.float32 if precision == "float32" else torch.float64
    data = data64 if precision == "float64" else to_tensors(win, N, device, torch.float32)
    n_obs = int(data64["w"].sum()) * nets[0].n_zones
    lay = make_layout(nets, device)
    table = WIDE_BOUNDS if bounds == "wide" else bounds
    lo, span, theta0 = (torch.zeros(C, P, dtype=torch.float64) for _ in range(3))
    for c, net in enumerate(nets):
        for i, k in enumerate(net.params):
            if table is None:
                theta0[c, i] = math.log(inits[c][k])
                continue
            a, b = table[k.split("_")[0]]
            lo[c, i], span[c, i] = math.log(a), math.log(b / a)
            frac = min(max(math.log(inits[c][k] / a) / math.log(b / a), 1e-3), 1 - 1e-3)
            theta0[c, i] = math.log(frac / (1 - frac))
    lo, span, theta0 = lo.to(device), span.to(device), theta0.to(device)

    def unpack(theta: Tensor, idx: Tensor) -> Tensor:
        return torch.exp(theta if table is None else lo[idx] + span[idx] * torch.sigmoid(theta))

    def objective(p: Tensor, idx: Tensor, d: dict) -> Tensor:
        """Fitting loss (float64) of the candidates idx with parameters p on data d."""
        sysd = discrete_systems(lay.select(idx), p, dt)
        if loss == "nll":
            return kalman_filter(*sysd, d)[0] / n_obs
        if loss in ("kstep", "kstep_w"):
            weighting = "inv_h" if loss == "kstep_w" else "equal"
            f = kstep_loss(*sysd, d, kstep_horizon, kstep_stride, warmup, weighting)
            return f.to(torch.float64)
        raise ValueError(f"loss must be 'nll', 'kstep' or 'kstep_w', got {loss!r}")

    def value_and_grad(theta: Tensor, idx: Tensor) -> tuple[Tensor, Tensor]:
        """Candidates whose covariance settles quickly and the others are evaluated
        separately: one slow candidate would put the whole batch on the scan path."""
        with torch.no_grad():
            Ad, _, Qd, r = discrete_systems(lay.select(idx), unpack(theta, idx).to(sys_dtype), dt)
            fast = settles_quickly(Ad, Qd, r, data["obs"])
        f, g = theta.new_empty(len(idx)), torch.zeros_like(theta)
        for sel in (fast, ~fast):
            if not bool(sel.any()):
                continue
            th = theta[sel].detach().requires_grad_(True)
            fs = objective(unpack(th, idx[sel]).to(sys_dtype), idx[sel], data)
            ok = torch.isfinite(fs)
            (gs,) = torch.autograd.grad(torch.where(ok, fs, 0.0).sum(), th)
            f[sel], g[sel] = fs.detach(), torch.nan_to_num(gs, nan=0.0, posinf=0.0, neginf=0.0)
        return f, g

    tol_change = 1e-9 if precision == "float64" else 1e-6  # float32 losses are noisier
    rec: dict = {}
    theta, f, converged, n_evals = lbfgs(
        value_and_grad, theta0, max_iter, tol_change=tol_change, record=rec
    )
    all_idx = torch.arange(C, device=device)
    with torch.no_grad():  # final values in float64, whatever precision the fit used
        p = unpack(theta, all_idx)
        total = kalman_filter(*discrete_systems(lay, p, dt), data64)[0]
        if precision != "float64":
            f = objective(p, all_idx, data64)
    p, total, f = p.cpu(), total.cpu(), f.cpu()
    seconds = (time.time() - t0) / C
    out = []
    for c, net in enumerate(nets):
        params = {k: float(p[c, i]) for i, k in enumerate(net.params)}
        at_bound = (
            []
            if table is None
            else [
                k
                for k in net.params
                if min(params[k] / table[k.split("_")[0]][0], table[k.split("_")[0]][1] / params[k])
                < 1.05
            ]
        )
        ok = math.isfinite(float(total[c]))
        out.append(FitResult(
            params=params, nll=float(total[c]) if ok else math.inf, n_obs=n_obs,
            n_params=len(net.params), converged=bool(converged[c]) and ok, seconds=seconds,
            n_evals=int(n_evals[c]), loss=float(f[c]) if ok else math.inf, at_bound=at_bound,
            n_iter=int(rec["n_iter"][c]), loss_at_iter={k: float(rec[k][c]) for k in TRACE_ITERS},
        ))  # fmt: skip
    return out
