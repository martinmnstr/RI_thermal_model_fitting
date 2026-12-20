"""Uninformed stepwise selection of RC network structures (Bacher & Madsen style).

No room adjacency is assumed. Start (`start`):
  "independent": every zone is its own 1R1C (C, R to ambient, solar gain, heating).
  "full":        additionally every pair of zones is connected by a resistance
                 (a wall between every two rooms).
Forward phase, each step tries every single extension:
  - edge:  a resistance between any two unconnected nodes (incl. ambient),
  - hidden: a new hidden node (thermal mass) hanging off any existing node,
  - wall:  replace an existing resistance a-b by a-h-b with a new mass h in between
           (a wall or envelope with heat capacity; turns 1R1C into TiTe),
  - solar: solar gain on a hidden node.
Augmentation (unknown inputs, `rcfit.models` disturb / augment elements): `aug_moves`
offers "aug <kind>@<zone>" as further forward moves (one element on one room, competing
with the structural moves under the same criterion), `aug_start` puts elements into the
start model. Structural moves keep the elements of the parent.
Optional prune phase (`prune`): try removing each edge, drop the least useful one while
that does not hurt, repeat.
All candidates are fitted in parallel processes, or together in one batch (`batch`, also
on the GPU); with `screen_iter` set, every candidate first gets a short fit and only the
`top_k` (or the `top_frac` share, successive halving) best by training loss are fitted on.

Criteria:
  "lr":  likelihood-ratio test on the training data, add if p < alpha, remove if p >= alpha.
  "val": h-step-ahead RMSE on validation data, add if it improves by min_rel_improve,
         remove if it does not get worse.
"""

import math
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from multiprocessing import get_context

import numpy as np
import torch

from rcfit.augment import augment_inputs
from rcfit.batch import fit_many
from rcfit.evaluate import kstep_forecasts
from rcfit.fit import fit_ml, loss_value
from rcfit.init import DISTURB_INIT, signature_init, with_disturbance_defaults
from rcfit.models import AMB, AUGMENT, DISTURB, Network, edge, network_from_dict, system
from rcfit.runs import safe_workers


@dataclass
class SearchConfig:
    dt: float = 0.25
    criterion: str = "lr"  # "lr" | "val" (24 h RMSE) | "val_loss" (fitting loss on val data)
    alpha: float = 0.01
    val_horizon: int = 96  # steps, for criterion "val" (96 = 24 h at 15 min)
    min_rel_improve: float = 0.02
    max_steps: int = 10
    max_hidden: int | None = None  # default: n_zones (+ extra_hidden)
    extra_hidden: int = 0  # with max_hidden None: cap = n_zones + extra_hidden
    exclude_moves: tuple[str, ...] = ()  # forward move types left out, e.g. ("hidden",)
    # physical prune: drop edges with R > phys_prune_R [K/kW] (every node keeps an edge),
    # refit once, keep it if the validation loss is at most phys_prune_tol (relative) worse;
    # done at the points in phys_prune_at ("start": after the first fit, "end") and after
    # every phys_prune_every-th accepted forward step (0 = never)
    phys_prune_R: float | None = None
    phys_prune_at: tuple[str, ...] = ("start", "end")
    phys_prune_every: int = 0
    phys_prune_tol: float = 0.01
    val_at_iter: bool = False  # trial: validation metrics at the iteration checkpoints
    start: str = "independent"  # "independent" | "full"
    prune: bool = False
    phases: tuple[str, ...] = ()  # e.g. ("prune", "forward"); default from `prune`
    floor_moves: bool = False  # forward move "floor on z": heating into a new mass node
    init: str = "generic"  # start values: "generic" | "signature" (daily energy signature)
    val_warmup: int = 0  # first steps of the validation data only settle the filter
    screen_iter: int | None = None  # L-BFGS iterations of the screening fits
    top_k: int = 3  # candidates fitted to convergence after screening (at least)
    # successive halving: keep max(top_k, ceil(top_frac * n)) candidates after screening
    top_frac: float | None = None
    # also fit from fresh start values and keep the better: True = every candidate,
    # "winner" = only the selected candidate of each step (half the cost), False = never
    cold_start: bool | str = True
    n_workers: int = 1
    # fit all candidates of a step together (rcfit.batch) on `device` ("cpu" | "cuda"),
    # at most batch_size at a time (memory); n_workers is then not used
    batch: bool = False
    device: str = "cpu"
    batch_size: int | None = None
    precision: str = "float64"  # of the batched fits: "float32" | "mixed" (see fit_many)
    fit_kwargs: dict = field(default_factory=dict)  # chunk, warmup, max_iter, ...
    # augmentation: element kinds offered per room as forward moves, e.g. ("rw", "four"),
    # and elements of the start model ("rw" = all rooms, "rw@z0" = one room)
    aug_moves: tuple[str, ...] = ()
    aug_start: tuple[str, ...] = ()
    # names of the u columns if u carries augment input columns (see `search_inputs`);
    # every candidate gets the columns of its own net.inputs. () = u is [Ta, Ps, Ph...]
    inputs: tuple[str, ...] = ()


def initial_network(n_zones: int, start: str = "independent") -> Network:
    edges = [(i, AMB) for i in range(n_zones)]
    if start == "full":
        edges += [(i, j) for i in range(n_zones) for j in range(i + 1, n_zones)]
    return Network(n_zones, 0, tuple(edges), tuple(range(n_zones)))


def with_elements(net: Network, elements: tuple[str, ...]) -> Network:
    """net with disturbance / augment elements added ("rw", "four@z1", ...), skipping
    those it already has."""
    dist, aug = list(net.disturb), list(net.augment)
    for x in elements:
        target = dist if x.partition("@")[0] in DISTURB else aug
        if x not in target:
            target.append(x)
    return replace(net, disturb=tuple(dist), augment=tuple(aug))


def element_moves(net: Network, kinds: tuple[str, ...]) -> list[tuple[str, Network]]:
    """Forward moves "aug <kind>@<zone>": one element on one room that does not have it."""
    out = []
    for kind in kinds:
        have = net.zones_of(kind)
        for i in range(net.n_zones):
            if i not in have:
                x = f"{kind}@{net.node(i)}"
                out.append((f"aug {x}", with_elements(net, (x,))))
    return out


def search_inputs(
    n_zones: int,
    kinds: tuple[str, ...],
    y: np.ndarray,
    u: np.ndarray,
    hour: np.ndarray,
    ref: slice = slice(None),
) -> tuple[np.ndarray, tuple[str, ...]]:
    """u with the input columns of every augment kind in `kinds` for all rooms appended,
    and the column names (for SearchConfig.inputs). rh / tset need data: not supported."""
    aug = tuple(k for k in AUGMENT if k in {x.partition("@")[0] for x in kinds})
    sup = Network(n_zones, augment=aug)
    return np.hstack([u, augment_inputs(sup, y, hour, ref=ref)]), sup.inputs


def select_inputs(net: Network, u: np.ndarray | None, names: tuple[str, ...]) -> np.ndarray:
    """The columns of `net.inputs` from u with columns `names` (() = u is already net's)."""
    if u is None or not names:
        return u
    return u[:, [names.index(k) for k in net.inputs]]


def initial_params(net: Network, C: float = 5.0, R: float = 5.0) -> dict[str, float]:
    """Generic starting values: C in kWh/K, R in K/kW, Aw in m2, noise in K."""
    defaults = {"C": C, "R": R, "Aw": 2.0, "sigma": 0.1, "e": 0.05}
    base = {k: defaults[k.split("_")[0]] for k in net.params if k.split("_")[0] in defaults}
    return with_disturbance_defaults(net, base)


def extensions(net: Network, max_hidden: int, floor: bool = False) -> list[tuple[str, Network]]:
    """All single-step extensions of `net` as (move description, child network)."""
    out = []
    nodes = [*range(net.n_nodes), AMB]
    for i, a in enumerate(nodes):
        for b in nodes[i + 1 :]:
            e = edge(a, b)
            if e not in net.edges and not (a == AMB and b == AMB):
                out.append((f"edge {net.node(e[0])}-{net.node(e[1])}", _add_edge(net, e)))
    if net.n_hidden < max_hidden:
        for k in range(net.n_nodes):
            out.append((f"hidden on {net.node(k)}", _add_hidden(net, k)))
        for a, b in net.edges:
            mv = f"wall {net.node(a)}-{net.node(b)}"
            out.append((mv, _split_edge(net, (a, b))))
    for k in range(net.n_zones, net.n_nodes):
        if k not in net.solar:
            out.append((f"solar on {net.node(k)}", replace(net, solar=(*net.solar, k))))
    if floor and net.n_hidden < max_hidden:
        for i in range(net.n_zones):
            if net.heat_node(i) == i:
                out.append((f"floor on {net.node(i)}", _add_floor(net, i)))
    return out


def _add_floor(net: Network, i: int) -> Network:
    """New mass node f connected to zone i; zone i's heating now enters f."""
    f = net.n_nodes
    heat = list(net.heat) if net.heat else list(range(net.n_zones))
    heat[i] = f
    return replace(net, n_hidden=net.n_hidden + 1, edges=(*net.edges, edge(i, f)), heat=tuple(heat))


def _add_edge(net: Network, e: tuple[int, int]) -> Network:
    return replace(net, edges=(*net.edges, e))


def _add_hidden(net: Network, k: int) -> Network:
    h = net.n_nodes
    return replace(net, n_hidden=net.n_hidden + 1, edges=(*net.edges, edge(k, h)))


def _split_edge(net: Network, e: tuple[int, int]) -> Network:
    h = net.n_nodes
    edges = tuple(x for x in net.edges if x != e) + (edge(e[0], h), edge(e[1], h))
    return replace(net, n_hidden=net.n_hidden + 1, edges=edges)


def physical_prune(net: Network, params: dict, max_R: float) -> tuple[Network, dict, dict]:
    """Drop edges with R > max_R, largest first, while every node keeps one edge.
    Returns the pruned network, its parameters and {edge name: R} of the removed edges."""
    edges, removed = list(net.edges), {}
    for e in sorted(net.edges, key=lambda e: -params[net.edge_name(e)]):
        if params[net.edge_name(e)] <= max_R:
            break
        rest = [x for x in edges if x != e]
        if all(any(k in x for x in rest) for k in e if k != AMB):
            edges = rest
            removed[net.edge_name(e)] = params[net.edge_name(e)]
    new = replace(net, edges=tuple(edges))
    return new, {k: v for k, v in params.items() if k in new.params}, removed


def removals(net: Network) -> list[tuple[str, Network]]:
    """All single-edge removals that leave every node with at least one edge."""
    out = []
    for e in net.edges:
        rest = tuple(x for x in net.edges if x != e)
        if all(any(k in x for x in rest) for k in range(net.n_nodes)):
            out.append((f"remove {net.node(e[0])}-{net.node(e[1])}", replace(net, edges=rest)))
    return out


def child_init(
    parent: Network, p: dict[str, float], child: Network, move: str = ""
) -> dict[str, float]:
    """Warm start: parent values for shared parameters, and new parameters chosen so the
    child starts close to the parent (weak new couplings; a new wall mass splits the old
    resistance in two halves and starts small; new elements start without effect,
    `rcfit.init.DISTURB_INIT`)."""
    r_vals = [v for k, v in p.items() if k.startswith("R_")]
    c_vals = [v for k, v in p.items() if k.startswith("C_")]
    defaults = {
        "R": 2 * max(r_vals),
        "C": 3 * float(np.median(c_vals)),
        "Aw": 0.5,
        "sigma": 0.02,
    }
    init = {
        k: p.get(k, DISTURB_INIT.get(k.split("_")[0], defaults.get(k.split("_")[0], 0.05)))
        for k in child.params
    }
    if move.startswith("wall "):
        a, b = move.split()[1].split("-")
        r_old = p[f"R_{a}_{b}"]
        h = child.node(child.n_nodes - 1)
        for k in child.params:
            if k.startswith("R_") and h in k.split("_") and k not in p:
                init[k] = r_old / 2
        init[f"C_{h}"] = 0.2 * float(np.median(c_vals))
    if move.startswith("floor "):
        h = child.node(child.n_nodes - 1)
        init[f"C_{h}"] = float(np.median(c_vals))
        init[f"R_{move.split()[2]}_{h}"] = 0.2 * float(np.median(r_vals))
    return init


def lr_pvalue(nll_parent: float, nll_child: float, df: int) -> float:
    """P-value of the likelihood-ratio test, 2 * (nll_parent - nll_child) ~ chi2(df)."""
    stat = max(2 * (nll_parent - nll_child), 0.0)
    return float(torch.special.gammaincc(torch.tensor(df / 2), torch.tensor(stat / 2)))


def _single_thread() -> None:
    torch.set_num_threads(1)  # one fit per process; avoid oversubscribing cores
    torch.set_num_interop_threads(1)


def fresh_params(net: Network, y_tr: np.ndarray, u_tr: np.ndarray, cfg: SearchConfig) -> dict:
    """Start values that do not depend on a parent model."""
    if cfg.init == "signature":
        return signature_init(net, y_tr, u_tr, cfg.dt)[0]
    return initial_params(net)


def _evaluate(args: tuple) -> dict:
    """Fit one candidate and score it. Runs in a worker process.

    Fits from the warm start `init` and, with cfg.cold_start True, also from fresh values
    (warm starts from a parent stuck in a poor optimum can stay stuck); keeps the better
    by the fitting loss. Scores on the validation data: the fitting loss ("val_loss"),
    the likelihood, the 1/h-weighted forecast loss and RMSE per horizon and zone.
    """
    move, net, init, y_tr, u_tr, y_val, u_val, cfg = args
    u_tr, u_val = (select_inputs(net, x, cfg.inputs) for x in (u_tr, u_val))
    t0 = time.time()
    starts = {"warm": init}
    if cfg.cold_start is True and move != "start":
        starts["cold"] = fresh_params(net, y_tr, u_tr, cfg)
    fits = {
        k: fit_ml(net, y_tr, u_tr, v, dt=cfg.dt, keep_iter_params=cfg.val_at_iter and k == "warm",
                  **cfg.fit_kwargs)
        for k, v in starts.items()
    }  # fmt: skip
    return _score(move, net, fits, y_val, u_val, cfg, time.time() - t0)


def _evaluate_batch(jobs: list[tuple]) -> list[dict]:
    """Like `_evaluate` for every job, but all candidates are fitted together
    (`batch.fit_many` on cfg.device), then scored one by one on the CPU."""
    _, _, _, y_tr, u_tr, _, _, cfg = jobs[0]
    t0 = time.time()
    nets = [j[1] for j in jobs]  # without elements (rcfit.batch): base inputs only
    u_tr = select_inputs(nets[0], u_tr, cfg.inputs)
    jobs = [(*j[:6], select_inputs(j[1], j[6], cfg.inputs), j[7]) for j in jobs]
    fit_kwargs = {k: v for k, v in cfg.fit_kwargs.items() if k != "scan"}
    kw = dict(dt=cfg.dt, device=cfg.device, batch_size=cfg.batch_size,
              precision=cfg.precision, **fit_kwargs)  # fmt: skip
    fits = [{"warm": r} for r in fit_many(nets, y_tr, u_tr, [j[2] for j in jobs], **kw)]
    cold = [i for i, j in enumerate(jobs) if cfg.cold_start is True and j[0] != "start"]
    if cold:
        inits = [fresh_params(nets[i], y_tr, u_tr, cfg) for i in cold]
        cold_fits = fit_many([nets[i] for i in cold], y_tr, u_tr, inits, **kw)
        for i, r in zip(cold, cold_fits, strict=True):
            fits[i]["cold"] = r
    seconds = (time.time() - t0) / len(jobs)  # fit time per candidate
    return [
        _score(j[0], j[1], f, j[5], j[6], cfg, seconds) for j, f in zip(jobs, fits, strict=True)
    ]


def _score(
    move: str, net: Network, fits: dict, y_val, u_val, cfg: SearchConfig, seconds: float
) -> dict:
    """Keep the better of the warm / cold fit and score it on the validation data."""
    best_start = min(fits, key=lambda k: fits[k].loss if np.isfinite(fits[k].loss) else np.inf)
    res = fits[best_start]
    out = {
        "move": move,
        "network": asdict(net),
        "params": res.params,
        "nll": res.nll,
        "train_loss": res.loss,
        "n_params": res.n_params,
        "converged": res.converged,
        "at_bound": res.at_bound,
        "seconds": seconds,
        "best_start": best_start,
        **{f"loss_{k}": f.loss for k, f in fits.items()},
        # optimiser progress of the warm fit (early-stopping studies): iterations used and
        # lowest training loss after k iterations
        "n_iter": fits["warm"].n_iter,
        "loss_at_iter": {str(k): v for k, v in fits["warm"].loss_at_iter.items()},
    }
    try:
        A = system(net, {k: torch.tensor(v, dtype=torch.float64) for k, v in res.params.items()})[0]
        A = A[: net.n_nodes, : net.n_nodes]  # thermal nodes only
        out["time_constants_h"] = sorted(float(t) for t in -1 / torch.linalg.eigvals(A).real)
    except Exception:  # noqa: BLE001 - diagnostics only
        out["time_constants_h"] = None
    if y_val is not None:
        w, loss = cfg.val_warmup, cfg.fit_kwargs.get("loss", "nll")
        horizons = sorted({1, 4, 24, cfg.val_horizon})
        try:
            starts_v, fc = kstep_forecasts(net, res.params, y_val, u_val, cfg.dt, horizons, w)
            for h, f in fc.items():
                per_zone = np.sqrt(np.nanmean((f - y_val[starts_v + h]) ** 2, axis=0))
                out[f"val_rmse_{h}"] = float(np.mean(per_zone))
                out[f"val_rmse_{h}_zones"] = [float(v) for v in per_zone]
            out["val_rmse_1"], out["val_rmse_h"] = (
                out["val_rmse_1"],
                out[f"val_rmse_{cfg.val_horizon}"],
            )
            out["val_nll"] = loss_value(net, res.params, y_val, u_val, cfg.dt, "nll", w)
            out["val_kstep_w"] = loss_value(net, res.params, y_val, u_val, cfg.dt, "kstep_w", w)
            if fits["warm"].params_at_iter:  # trial: how the ranking evolves with iterations
                out["val_at_iter"] = {
                    str(k): _val_metrics(net, pk, y_val, u_val, cfg, w)
                    for k, pk in fits["warm"].params_at_iter.items()
                }
                out["params_at_iter"] = {str(k): v for k, v in fits["warm"].params_at_iter.items()}
            out["val_loss"] = (
                out["val_nll"]
                if loss == "nll"
                else (
                    out["val_kstep_w"]
                    if loss == "kstep_w"
                    else loss_value(net, res.params, y_val, u_val, cfg.dt, loss, w)
                )
            )
        except Exception:  # noqa: BLE001 - e.g. unstable candidate: never selected
            out["val_loss"] = out["val_rmse_h"] = np.inf
    return out


def _val_metrics(net: Network, params: dict, y_val, u_val, cfg: SearchConfig, w: int) -> dict:
    out = {}
    try:
        starts_v, fc = kstep_forecasts(net, params, y_val, u_val, cfg.dt, [1, 4, 24, 96], w)
        for h, f in fc.items():
            out[f"rmse_{h}"] = float(
                np.mean(np.sqrt(np.nanmean((f - y_val[starts_v + h]) ** 2, 0)))
            )
        for loss in ("nll", "kstep_w"):
            out[loss] = loss_value(net, params, y_val, u_val, cfg.dt, loss, w)
    except Exception:  # noqa: BLE001 - unstable intermediate parameters
        out["error"] = True
    return out


def _phys_step(net: Network, current: dict, data: tuple, cfg: SearchConfig, where: str) -> dict:
    """One physical-prune step (see SearchConfig.phys_prune_R); logged like a search step."""
    t0 = time.time()
    new, init, removed = physical_prune(net, current["params"], cfg.phys_prune_R)
    step = {"phase": "phys", "where": where, "parent": net.describe(),
            "parent_params": current["params"], "removed": removed, "candidates": [],
            "accepted": None}  # fmt: skip
    if removed:
        r = _evaluate(("phys prune", new, init, *data))
        ref = current.get("val_loss", current["train_loss"])
        val = r.get("val_loss", r["train_loss"])
        r["p_value"] = None
        step["candidates"] = [r]
        if np.isfinite(val) and val <= ref + cfg.phys_prune_tol * abs(ref):
            step["accepted"] = "phys prune"
    step["seconds"] = time.time() - t0
    return step


def _finite(x: float) -> float:
    return x if np.isfinite(x) else np.inf


def _fit_candidates(mapper, jobs: list[tuple], cfg: SearchConfig) -> list[dict]:
    """Fit all candidates; with screening, short fits first and full fits for the top_k."""

    def run(js: list[tuple]) -> list[dict]:
        return _evaluate_batch(js) if cfg.batch else list(mapper(_evaluate, js))

    if cfg.screen_iter is None:
        return run(jobs)
    screen_cfg = replace(cfg, fit_kwargs={**cfg.fit_kwargs, "max_iter": cfg.screen_iter})
    short = run([(*j[:7], screen_cfg) for j in jobs])  # val metrics too
    order = sorted(range(len(jobs)), key=lambda i: _finite(short[i]["train_loss"]))
    n_keep = (
        cfg.top_k if cfg.top_frac is None else max(cfg.top_k, math.ceil(cfg.top_frac * len(jobs)))
    )
    top = order[:n_keep]
    full_cfg = replace(cfg, cold_start=False)  # start from the better short fit
    full_jobs = [(*jobs[i][:2], short[i]["params"], *jobs[i][3:7], full_cfg) for i in top]
    full = run(full_jobs)
    results = []
    for rank, i in enumerate(order):
        r = full[top.index(i)] if i in top else {**short[i], "screened_out": True}
        r["screen_loss"], r["screen_rank"] = short[i]["train_loss"], rank
        if i in top:  # keep the screening fit's cost and progress (the full fit continues it)
            r["screen_seconds"] = short[i]["seconds"]
            r["screen_loss_at_iter"] = short[i]["loss_at_iter"]
            r["screen_val_loss"] = short[i].get("val_loss")
        results.append(r)
    return results


def discover(
    y_tr: np.ndarray,
    u_tr: np.ndarray,
    y_val: np.ndarray | None,
    u_val: np.ndarray | None,
    cfg: SearchConfig,
    log=print,
    on_step=None,
) -> dict:
    """Run the stepwise search. Returns the step log, final network and parameters.

    on_step(result_so_far) is called after every step (e.g. to save partial trees).
    """
    n_zones = y_tr.shape[1]
    max_hidden = n_zones + cfg.extra_hidden if cfg.max_hidden is None else cfg.max_hidden
    net = with_elements(initial_network(n_zones, cfg.start), cfg.aug_start)
    data = (y_tr, u_tr, y_val, u_val, cfg)

    def fresh(net: Network) -> dict:
        return fresh_params(net, y_tr, select_inputs(net, u_tr, cfg.inputs), cfg)

    current = _evaluate(("start", net, fresh(net), *data))
    start = dict(current)
    log(f"start: {net.describe()} nll={current['nll']:.1f}")
    steps = []

    def phys(where: str) -> None:
        nonlocal current, net
        step = _phys_step(net, current, data, cfg, where)
        steps.append({"step": len(steps), **step})
        if step["accepted"]:
            current = step["candidates"][0]
            net = network_from_dict(current["network"])
        log(f"phys prune ({where}): removed {len(step['removed'])}, "
            f"{'accept' if step['accepted'] else 'keep'}")  # fmt: skip

    if cfg.phys_prune_R is not None and "start" in cfg.phys_prune_at:
        phys("start")
    n_forward = 0
    parallel = cfg.n_workers > 1 and not cfg.batch
    pool_cm = (
        ProcessPoolExecutor(safe_workers(cfg.n_workers), get_context("spawn"), _single_thread)
        if parallel
        else nullcontext()
    )
    with pool_cm as pool:
        mapper = pool.map if parallel else map
        phases = list(cfg.phases) or (["forward", "prune"] if cfg.prune else ["forward"])
        for phase in phases:
            for _ in range(cfg.max_steps):
                t0 = time.time()
                if phase == "forward":
                    cands = [
                        (mv, c)
                        for mv, c in extensions(net, max_hidden, cfg.floor_moves)
                        + element_moves(net, cfg.aug_moves)
                        if mv.split()[0] not in cfg.exclude_moves
                    ]
                else:
                    cands = removals(net)
                if not cands:
                    break
                p = current["params"]
                jobs = [(mv, c, child_init(net, p, c, mv), *data) for mv, c in cands]
                results = _fit_candidates(mapper, jobs, cfg)
                for r in results:
                    big, small = (r, current) if phase == "forward" else (current, r)
                    r["p_value"] = lr_pvalue(
                        small["nll"], big["nll"], big["n_params"] - small["n_params"]
                    )
                best, accept = _select(current, results, cfg, phase)
                cold = None
                if accept and cfg.cold_start == "winner":
                    cnet = network_from_dict(best["network"])
                    cold = _evaluate((best["move"], cnet, fresh(cnet), *data))
                    if cold["train_loss"] < best["train_loss"]:
                        best = {**cold, "p_value": best.get("p_value"), "best_start": "cold"}
                steps.append(
                    {
                        "step": len(steps),
                        "phase": phase,
                        "parent": net.describe(),
                        "parent_params": current["params"],
                        "seconds": time.time() - t0,
                        "candidates": results,  # incl. parameters (offline heuristics)
                        "accepted": best["move"] if accept else None,
                        "winner_cold_train_loss": None if cold is None else cold["train_loss"],
                        "winner_warm_train_loss": None
                        if cold is None
                        else min(r["train_loss"] for r in results if r["move"] == best["move"]),
                    }
                )
                log(
                    f"{phase} step {len(steps) - 1}: {len(results)} candidates in "
                    f"{time.time() - t0:.0f}s, best '{best['move']}' nll={best['nll']:.1f} "
                    f"p={best['p_value']:.2g} -> {'accept' if accept else 'stop'}"
                )
                if accept:
                    current, net = best, network_from_dict(best["network"])
                    n_forward += phase == "forward"
                    if (
                        cfg.phys_prune_R is not None
                        and phase == "forward"
                        and cfg.phys_prune_every
                        and n_forward % cfg.phys_prune_every == 0
                    ):
                        phys(f"forward {n_forward}")
                if on_step is not None:
                    on_step({"steps": steps, "network": asdict(net), "describe": net.describe(),
                             "start": start, **current})  # fmt: skip
                if not accept:
                    break
    if cfg.phys_prune_R is not None and "end" in cfg.phys_prune_at:
        phys("end")
    return {"steps": steps, "network": asdict(net), "describe": net.describe(), "start": start,
            **current}  # fmt: skip


def _select(current: dict, results: list[dict], cfg: SearchConfig, phase: str) -> tuple[dict, bool]:
    ok = [r for r in results if np.isfinite(r["nll"]) and not r.get("screened_out")]
    if cfg.criterion == "lr":
        best = min(ok, key=lambda r: r["nll"])
        sig = best["p_value"] < cfg.alpha
        return best, sig if phase == "forward" else not sig
    if cfg.criterion == "val_loss":
        best = min(ok, key=lambda r: r["val_loss"])
        if phase == "forward":
            gain = current["val_loss"] - best["val_loss"]
            return best, gain > cfg.min_rel_improve * abs(current["val_loss"])
        return best, best["val_loss"] <= current["val_loss"]
    best = min(ok, key=lambda r: r["val_rmse_h"])
    if phase == "forward":
        return best, best["val_rmse_h"] < (1 - cfg.min_rel_improve) * current["val_rmse_h"]
    return best, best["val_rmse_h"] <= current["val_rmse_h"]
