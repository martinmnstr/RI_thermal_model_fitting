# %% [markdown]
# New augmentation ideas on fixed structures (notes/22_augment_deep_dive.md), 12 buildings of
# configs/17_augtree_constrained.yaml `fixed` (plain run-12 final trees, same fit settings and
# test windows as explore_12_augment.py / explore_17_constrained.py, so base / four_cond /
# four_condp ... of those caches are the references).
#   Known-input physics corrections (rcfit.models xw, pg):
#     xw_sol   solar aperture modulated by the time of day (Ps x sin / cos 24 / 12 h) + Ps
#     xw_inf   Ta coupling, wind x (Ta - 21), wind
#     xw_all   both
#     pg       extra share of the heating power Ph into the air node (unknown split)
#     pg_xw    pg + xw_all
#     pg_xw_fc pg + xw_all + restricted people elements (four + condp)
#     ig       constant heat gain per room (the mean internal gain; four is zero-mean)
#     ig_four, ig_fc (+ condp), ig_sol_fc (+ solar terms), ig_all_fc (+ pg + all xw)
#   Oracle ladder (output-space ceilings; true simulator signals as input columns with a
#   fitted gain per room, through the rh / tset elements):
#     o_win / o_ihs / o_both      true window flow win (Ta - 21) / 10, true internal gains
#     o_winp / o_ihsp / o_bothp   the same signals replaced by their mean hour-of-day profile
#                                 of the training window (best a clock-only element can do)
# Resume-safe, one JSON per fit in <run>/cache. Run:
#   python scripts/explore_22_ideas.py configs/17_augtree_constrained.yaml [<run>] [--procs N]
#   [--only o_]   only the variants whose name starts with this prefix (e.g. the oracle ladder)
# Report: python scripts/analyse_22_ideas.py <run>

# %%
import json
import multiprocessing as mp
import re
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import explore_10_residuals as r10  # noqa: E402
import explore_12_augment as e12  # noqa: E402
import explore_17_constrained as e17  # noqa: E402

from rcfit import models  # noqa: E402
from rcfit.augment import augment_inputs, hour_of_day  # noqa: E402
from rcfit.data import internal_gains, load_building, model_data  # noqa: E402
from rcfit.fit import WIDE_BOUNDS, fit_ml, loss_value  # noqa: E402
from rcfit.init import with_disturbance_defaults  # noqa: E402
from rcfit.models import network_from_dict, system  # noqa: E402
from rcfit.runs import load_config, make_run_dir  # noqa: E402

SOL = ("Ps", "Pss24", "Psc24", "Pss12", "Psc12")
INF = ("Ta", "windT", "wind")
# name: (augment, xw features, oracle columns (rh: window flow, tset: ihs; "p" = profile),
# weight of the energy-balance prior on the steady-state UA (0 = none))
VARIANTS = {
    "xw_sol": (("xw",), SOL, (), 0),
    "xw_inf": (("xw",), INF, (), 0),
    "xw_all": (("xw",), SOL + INF, (), 0),
    "pg": (("pg",), (), (), 0),
    "pg_xw": (("pg", "xw"), SOL + INF, (), 0),
    "pg_xw_fc": (("pg", "xw", "four", "condp"), SOL + INF, (), 0),
    "ig": (("xw",), ("one",), (), 0),
    "ig_four": (("xw", "four"), ("one",), (), 0),
    "ig_fc": (("xw", "four", "condp"), ("one",), (), 0),
    "ig_sol_fc": (("xw", "four", "condp"), ("one",) + SOL, (), 0),
    "ig_all_fc": (("pg", "xw", "four", "condp"), ("one",) + SOL + INF, (), 0),
    # energy-balance prior on the steady-state UA (weight in K^2; the loss is ~0.2 K^2)
    "base_ub": ((), (), (), 0.02),
    "four_condp_ub": (("four", "condp"), (), (), 0.02),
    "ig_fc_ub": (("xw", "four", "condp"), ("one",), (), 0.02),
    # physical upper bound on the solar aperture of every node [m2] (AW_MAX), no prior
    "base_aw": ((), (), (), 0),
    "four_aw": (("four",), (), (), 0),
    "four_condp_aw": (("four", "condp"), (), (), 0),
    "four_cond_aw": (("four", "cond"), (), (), 0),
    "o_win": (("rh",), (), ("win",), 0),
    "o_winp": (("rh",), (), ("winp",), 0),
    "o_ihs": (("tset",), (), ("ihs",), 0),
    "o_ihsp": (("tset",), (), ("ihsp",), 0),
    "o_both": (("rh", "tset"), (), ("win", "ihs"), 0),
    "o_bothp": (("rh", "tset"), (), ("winp", "ihsp"), 0),
    # element grid on aug24 (owner 2026-12-03, notes/25l, config 28_aug_grid): every element
    # alone and combined, with one plain refit (g_base) as the common reference; "_pr" = UA
    # prior + solar aperture <= 3 m2, as fit_kwargs ua_prior_lam / aw_max of the search runs
    "g_base": ((), (), (), 0),
    "g_four": (("four",), (), (), 0),
    "g_cond": (("cond",), (), (), 0),
    "g_condp": (("condp",), (), (), 0),
    "g_rwosc": ((), (), (), 0),
    "g_four_cond": (("four", "cond"), (), (), 0),
    "g_four_condp": (("four", "condp"), (), (), 0),
    "g_rwosc_four": (("four",), (), (), 0),
    "g_rwosc_cond": (("cond",), (), (), 0),
    "g_rwosc_four_cond": (("four", "cond"), (), (), 0),
    "g_base_pr": ((), (), (), 0.02),
    "g_four_cond_pr": (("four", "cond"), (), (), 0.02),
    "g_four_condp_pr": (("four", "condp"), (), (), 0.02),
    "g_rwosc_cond_pr": (("cond",), (), (), 0.02),
}
DISTURB = {v: ("rw", "osc") for v in VARIANTS if v.startswith("g_rwosc")}  # disturbance states
AW_MAX = {"base_aw": 3.0, "four_aw": 3.0, "four_condp_aw": 3.0, "four_cond_aw": 3.0}
AW_MAX |= {v: 3.0 for v in VARIANTS if v.startswith("g_") and v.endswith("_pr")}
THREADS_START = 425
W = r10.W


def oracle_columns(B: dict, net, kinds: tuple[str, ...], a: int, b: int) -> np.ndarray:
    """u with the rh / tset columns replaced by the oracle signals of the simulator."""
    df, rooms, u = B["df"], B["rooms"], B["u"].copy()
    dT = (df["wea_Tair_out"].to_numpy(float)[:, None] - 21.0) / 10.0
    win = np.column_stack([df[f"{r}_win"].fillna(0.0) for r in rooms])
    sig = {"win": win * dT, "ihs": internal_gains(df, rooms).to_numpy()}
    slot = np.round(B["hour"] * 4).astype(int) % 96
    for kind in kinds:
        base = kind.removesuffix("p") if kind != "winp" else "win"
        x = win if kind == "winp" else sig[base]
        if kind.endswith("p"):  # mean daily profile of the training window
            x = pd.DataFrame(x[a:b]).groupby(slot[a:b]).mean().reindex(slot).to_numpy()
            if kind == "winp":
                x = x * dT  # profile of the opening, times the current driving temperature
        col = "rh" if base == "win" else "tset"
        for i in range(len(rooms)):
            u[:, net.inputs.index(f"{col}_{net.node(i)}")] = x[:, i] if x.ndim > 1 else x
    return u


def ua_reference(B: dict, a: int, b: int) -> float:
    """Envelope conductance [W/K] from the energy balance of the training window as a real
    building has it: daily means of the heating power = UA (T_in - Ta) - Ag Ps (no internal
    gains, no storage: biased low where gains are large)."""
    y, u = B["y"][a:b], B["u"][a:b]
    day = np.cumsum(np.diff(B["hour"][a:b], prepend=0.0) < 0)
    daily = lambda x: pd.Series(x).groupby(day).mean().to_numpy()  # noqa: E731
    ph, ps = daily(u[:, 2 : 2 + y.shape[1]].sum(1)), daily(u[:, 1])
    dT = daily(np.nanmean(y, 1) - u[:, 0])
    k = np.linalg.lstsq(np.column_stack([dT, -ps]), ph, rcond=None)[0]
    if k[1] < 0 or k[0] <= 0:
        k = np.linalg.lstsq(dT[:, None], ph, rcond=None)[0]
    return float(max(1000 * k[0], 20.0))


def ua_prior(net, ua_ref: float, lam: float, sigma: float = 0.7):
    """Penalty lam (log(UA_ss / UA_ref) / sigma)^2 on the steady-state conductance of the RC
    network (1 kW spread over the rooms / mean zone temperature rise, as explore_22_absorb
    `physics`): a prior from the energy balance, wide (sigma 0.7 = a factor 2)."""
    n, m = net.n_nodes, net.n_zones
    zone = [net.heat_node(i) for i in range(m)]

    def penalty(p: dict[str, torch.Tensor]) -> torch.Tensor:
        A, Bm, _ = system(net, p)
        x = torch.linalg.solve(-A[:n, :n], Bm[:n, 2 : 2 + m].sum(1) / m)
        ua = 1000.0 / x[zone].mean()
        return lam * (torch.log(ua / ua_ref) / sigma) ** 2

    return penalty


def building(tree_path: str, net) -> dict:
    d = json.loads(Path(tree_path).read_text())
    df = load_building(d["path"])
    y, u, rooms = model_data(df)
    u = pd.DataFrame(u).ffill().fillna(0.0).to_numpy()
    a, b = d["train"]
    hour = hour_of_day(df["day_of_the_year"].to_numpy(), r10.DT)
    wx = {"Ta": u[:, 0], "Ps": u[:, 1], "wind": df["wea_vWind"].to_numpy(float)}
    rh = df[[f"{r}_rh" for r in rooms]].to_numpy(float)
    tset = df[[f"{r}_Tset" for r in rooms]].to_numpy(float)
    ux = np.hstack([u, augment_inputs(net, y, hour, rh, tset, ref=slice(a, b), weather=wx)])
    return {"d": d, "df": df, "y": y, "u": ux, "rooms": rooms, "hour": hour}


def refit(tree_path: str, variant: str, out: str) -> None:
    augment, xw, oracle, prior = VARIANTS[variant]
    if xw:
        models.XW_FEATURES = xw
    d = json.loads(Path(tree_path).read_text())
    net = replace(
        network_from_dict(d["network"]), augment=augment, disturb=DISTURB.get(variant, ())
    )
    B = building(tree_path, net)
    a, b = d["train"]
    c = d["val_end"]
    u = oracle_columns(B, net, oracle, a, b) if oracle else B["u"]
    y = B["y"]
    init = with_disturbance_defaults(net, d["params"])
    t0 = time.time()
    kw = {}
    if prior:
        kw["penalty"] = ua_prior(net, ua_reference(B, a, b), prior)
    bounds = WIDE_BOUNDS | ({"Aw": (1e-4, AW_MAX[variant])} if variant in AW_MAX else {})
    if variant in AW_MAX:  # start inside the box
        init = {
            k: min(v, AW_MAX[variant] * 0.9) if k.startswith("Aw_") else v for k, v in init.items()
        }
    res = fit_ml(net, y[a:b], u[a:b], init, dt=r10.DT, bounds=bounds, **r10.FIT, **kw)
    secs = time.time() - t0
    tests = {k: tuple(v) for k, v in d["test_windows"].items()}
    val = loss_value(net, res.params, y[b - W : c], u[b - W : c], r10.DT, "kstep_w", W)
    rec = {"building": e12.stem(tree_path), "variant": variant, "tree": tree_path,
           "vent": int(re.search(r"vent(\d)", d["path"]).group(1)), "seconds": secs,
           "n_iter": res.n_iter, "converged": res.converged, "at_bound": res.at_bound,
           "network": {"augment": augment, "xw": xw}, "train_loss": res.loss, "val_loss": val,
           "params": res.params, "plain_params": d["params"],
           "scores": r10.window_scores(net, res.params, y, u, tests)}  # fmt: skip
    e12.write_json(out, rec)


def run_job(job: tuple) -> None:
    torch.set_num_threads(1)
    try:
        refit(*job)
    except Exception:
        e12.write_json(job[-1], {"error": traceback.format_exc(), "job": list(job)})


def main() -> None:
    cfg = load_config(sys.argv[1])
    fx = cfg["fixed"]
    argv = sys.argv[2:]
    procs = int(argv.pop(argv.index("--procs") + 1)) if "--procs" in argv else 4
    only = argv.pop(argv.index("--only") + 1) if "--only" in argv else ""
    args = [a for a in argv if not a.startswith("--")]
    run = Path(args[0]) if args else make_run_dir({**cfg, "name": cfg.get("name", "22_ideas")})
    cache = run / "cache"
    cache.mkdir(exist_ok=True)
    jobs = [
        (t, v, str(cache / f"{e12.stem(t)}__{v}.json"))
        for v in VARIANTS
        if v.startswith(only)
        for t in e17.trees(Path(fx["run12"]), fx["buildings"])
    ]
    pending = [j for j in jobs if not Path(j[-1]).exists()]
    print(f"{run}: {len(pending)} of {len(jobs)} fits to do, {procs} procs", flush=True)
    ctx = mp.get_context("spawn")
    running: list = []
    while pending or running:
        running = [p for p in running if p.is_alive()]
        if pending and len(running) < procs and e12.user_threads() + 6 < THREADS_START:
            p = ctx.Process(target=run_job, args=(pending.pop(0),))
            p.start()
            running.append(p)
            time.sleep(2)
        else:
            time.sleep(5)
    (run / "done.txt").write_text(time.strftime("%Y-%m-%d %H:%M") + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
