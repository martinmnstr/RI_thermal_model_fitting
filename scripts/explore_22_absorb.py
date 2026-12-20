# %% [markdown]
# What do the augmentation elements absorb? (notes/22_augment_deep_dive.md)
# No new fits: reads the cached refits of explore_12_augment.py (run 12 structures, all
# in-model variants) and explore_17_constrained.py (condp, frozen physics, penalty) for the
# buildings of the set aug24 (configs/14_augtree.yaml), rebuilds the heat flow of every
# element per room (four: q(t); cond/condp: H (Ta - T); rw/ou: filtered state; osc: gain
# x filtered oscillator) on the training and the first test window and compares it with
# the simulator oracle: ihs (internal gains, kW) and win (window opening, as the flow
# regressor win * (Ta - T)). Also: physics of the refit vs the plain refit (steady-state
# UA incl. the mean conductance of cond, total capacity) and how much of the k-step errors
# the oracle signals still explain after each variant.
# Run:    python scripts/explore_22_absorb.py configs/14_augtree.yaml [<run dir>] [--report]
# (without a run dir one is created; resume-safe: one JSON per fit in <run>/cache)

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
from rcfit.augment import apply_inputs, conductance  # noqa: E402
from rcfit.data import internal_gains  # noqa: E402
from rcfit.kalman import kalman_filter, make_windows, to_tensors  # noqa: E402
from rcfit.models import (  # noqa: E402
    FOURIER_PERIODS,
    OSC_PERIODS,
    discrete_system,
    network_from_dict,
    system,
)
from rcfit.runs import load_config, make_run_dir, safe_workers  # noqa: E402

W, DT, HORIZONS = r10.W, r10.DT, r10.HORIZONS
RUN12 = Path("runs/20261020_002844_12_final")
RUN17 = Path("runs/20261021_024448_17_constrained_fixed")
SOURCES = {"e12": (RUN12 / "analysis/augment/cache", e12.VARIANTS),
           "e17": (RUN17 / "cache", {k: v[:2] for k, v in e17.VARIANTS.items()})}  # fmt: skip
KINDS = ("four", "cond", "condp", "rw", "ou", "osc", "xw", "pg")
FAST = 96  # steps; the fast part of a series = series minus its centred 24 h mean


# %% element heat flows and oracle signals (worker)
def element_flows(net, p: dict, B: dict, s: int, e: int) -> dict[str, np.ndarray]:
    """Heat flow [kW] per element kind and room on the steps [s + W, e): (e - s - W, m).
    The filter of rw / ou / osc restarts at s (as in the test scoring)."""
    y, u, hour = B["y"][s:e], B["u"][s:e], B["hour"][s:e]
    m, out = net.n_zones, {}
    for kind in KINDS:
        out[kind] = np.zeros((e - s, m))
    for i in net.zones_of("four"):
        z = net.node(i)
        out["four"][:, i] = sum(
            p[f"fa{P}_{z}"] * np.sin(2 * np.pi * hour / P)
            + p[f"fb{P}_{z}"] * np.cos(2 * np.pi * hour / P)
            for P in FOURIER_PERIODS
        )
    for kind in ("cond", "condp"):
        H = conductance(net, p, hour, kind)
        for k, i in enumerate(net.zones_of(kind)):
            out[kind][:, i] = H[:, k] * (u[:, 0] - y[:, i])
    for i in net.zones_of("xw"):
        out["xw"][:, i] = sum(
            p[f"gx{k}_{net.node(i)}"] * u[:, net.inputs.index(f"xw_{f}")]
            for k, f in enumerate(models.XW_FEATURES)
        )
    for i in net.zones_of("pg"):
        out["pg"][:, i] = p[f"gpg_{net.node(i)}"] * u[:, 2 + i]
    if net.disturb:
        pt = {k: torch.tensor(v, dtype=torch.float64) for k, v in p.items()}
        with torch.no_grad():
            data = to_tensors(make_windows(y, u), net.n_states, n_zero=net.n_disturb)
            data = apply_inputs(net, pt, data)
            xf = kalman_filter(*discrete_system(net, pt, DT), data, keep_states=True)[1][0].numpy()
        k = net.n_nodes
        for kind in ("rw", "ou"):
            for i in net.zones_of(kind):
                out[kind][:, i] = xf[:, k]
                k += 1
        for P in OSC_PERIODS:
            for i in net.zones_of("osc"):
                out["osc"][:, i] += p[f"go_o{P}_{net.node(i)}"] * xf[:, k]
            k += 2
    return {kind: x[W:] for kind, x in out.items()}


def oracle(B: dict, s: int, e: int) -> dict[str, np.ndarray]:
    """Oracle per room on [s + W, e): ihs [kW] (merged rooms added to the living room),
    wflow = win * (Ta - T) [K] and the real-life regressors dT = Ta - T, Ps, Ph."""
    df, rooms, y, u = B["df"], B["rooms"], B["y"], B["u"]
    sl = slice(s + W, e)
    ihs = internal_gains(df, rooms).to_numpy()[sl]
    win = np.column_stack([df[f"{r}_win"].fillna(0.0) if f"{r}_win" in df else np.zeros(len(df))
                           for r in rooms])[sl]  # fmt: skip
    dT = u[sl, :1] - y[sl]
    m = len(rooms)
    return {"ihs": ihs, "win": win, "wflow": win * dT, "dT": dT,
            "Ps": np.repeat(u[sl, 1:2], m, 1), "Ph": u[sl, 2 : 2 + m]}  # fmt: skip


def fast(x: np.ndarray) -> np.ndarray:
    """Series minus its centred 24 h moving mean (column-wise; NaN-safe)."""
    return x - pd.DataFrame(x).rolling(FAST, center=True, min_periods=FAST // 2).mean().to_numpy()


def ols_r2(y: np.ndarray, X: np.ndarray) -> float:
    """R^2 of y on the columns of X (with constant) over the rows where all are finite."""
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    if ok.sum() < 50 or np.var(y[ok]) < 1e-12:
        return np.nan
    A = np.column_stack([np.ones(ok.sum()), X[ok]])
    beta = np.linalg.lstsq(A, y[ok], rcond=None)[0]
    return float(1 - np.var(y[ok] - A @ beta) / np.var(y[ok]))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 50 or np.std(a[ok]) < 1e-9 or np.std(b[ok]) < 1e-9:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def flow_stats(q: np.ndarray, o: dict) -> list[dict]:
    """Per room: how much of the fast part of the element heat flow q is explained by the
    oracle (people: ihs + window flow) and by the real-life physical regressors
    (Ta - T, Ps, Ph), and the correlations. q (T, m)."""
    rows = []
    for i in range(q.shape[1]):
        qf = fast(q[:, [i]])[:, 0]
        f = {k: fast(v[:, [i]])[:, 0] for k, v in o.items()}
        people = np.column_stack([f["ihs"], f["wflow"]])
        phys = np.column_stack([f["dT"], f["Ps"], f["Ph"]])
        rows.append({
            "q_mean_kW": float(np.nanmean(q[:, i])), "q_rms_kW": float(np.sqrt(np.nanmean(q[:, i] ** 2))),
            "q_fast_rms_kW": float(np.sqrt(np.nanmean(qf**2))),
            "ihs_mean_kW": float(np.nanmean(o["ihs"][:, i])),
            "corr_ihs": corr(qf, f["ihs"]), "corr_wflow": corr(qf, f["wflow"]),
            "corr_dT": corr(qf, f["dT"]), "corr_Ps": corr(qf, f["Ps"]), "corr_Ph": corr(qf, f["Ph"]),
            "r2_people": ols_r2(qf, people), "r2_phys": ols_r2(qf, phys),
            "r2_joint": ols_r2(qf, np.column_stack([people, phys])),
        })  # fmt: skip
    return rows


def slots(hour: np.ndarray) -> np.ndarray:
    return np.round(hour * 4).astype(int) % 96


def profile_corr(x: np.ndarray, z: np.ndarray, sl: np.ndarray) -> float:
    """Correlation of the mean daily profiles (96 slots) of two series."""
    px = pd.Series(x).groupby(sl).mean()
    pz = pd.Series(z).groupby(sl).mean()
    return corr(px.to_numpy(), pz.to_numpy())


def ceilings(B: dict, a: int, b: int, tw: tuple) -> dict:
    """Share of the variance of the oracle signals (summed over rooms: ihs, win * (Ta - T))
    that a clock-only model can explain on the test window: slot profile (96 values) and
    weekday x hour profile (168 cells, the sim weekday phase is arbitrary), both fitted on
    the training window; and 24 h persistence (value one day earlier)."""
    o = oracle(B, 0, len(B["y"]))
    hour, day = B["hour"][W:], np.cumsum(np.diff(B["hour"], prepend=0.0) < 0)[W:]
    out = {}
    for name, x in (("ihs", o["ihs"].sum(1)), ("wflow", np.nansum(o["wflow"], 1))):
        tr, te = slice(a - W, b - W), slice(tw[0] - W, tw[1] - W)
        for cell, key in (("slot", slots(hour)), ("wk", (day % 7) * 24 + hour.astype(int))):
            m = pd.Series(x[tr]).groupby(key[tr]).mean()
            pred = pd.Series(key[te]).map(m).fillna(x[tr].mean()).to_numpy()
            out[f"{name}_{cell}"] = float(1 - np.var(x[te] - pred) / np.var(x[te]))
        out[f"{name}_persist24"] = float(1 - np.var(x[te][96:] - x[te][:-96]) / np.var(x[te][96:]))
    return out


def energy_balance_ua(B: dict, a: int, b: int) -> float:
    """Reference envelope conductance [W/K] from the energy balance of the training window
    (daily means, oracle internal gains used): Ph + ihs = UA (T_in - Ta) - Ag Ps, UA, Ag >= 0.
    Ignores storage; only a rough reference (the sims are not steady)."""
    o = oracle(B, a - W, b)  # rows a .. b
    y, u = B["y"][a:b], B["u"][a:b]
    day = np.cumsum(np.diff(B["hour"][a:b], prepend=0.0) < 0)
    ph = pd.Series(o["Ph"].sum(1) + o["ihs"].sum(1)).groupby(day).mean().to_numpy()
    dT = pd.Series(np.nanmean(y, 1) - u[:, 0]).groupby(day).mean().to_numpy()
    ps = pd.Series(u[:, 1]).groupby(day).mean().to_numpy()
    k = np.linalg.lstsq(np.column_stack([dT, -ps]), ph, rcond=None)[0]
    if k[1] < 0:  # no solar gain identifiable: UA from dT alone
        k = np.linalg.lstsq(dT[:, None], ph, rcond=None)[0]
    return float(1000 * k[0])


def energy_budget(net, p: dict, B: dict, s: int, e: int) -> dict:
    """Mean powers [kW, house] of the filtered model on [s + W, e): heating Ph, solar Aw Ps,
    heat leaving through the edges to ambient, the cond / condp flow, and the energy stored
    in the masses (sum C dT/dt, hidden and zone nodes) as the rest of the budget."""
    y, u = B["y"][s:e], B["u"][s:e]
    pt = {k: torch.tensor(v, dtype=torch.float64) for k, v in p.items()}
    with torch.no_grad():
        data = to_tensors(make_windows(y, u), net.n_states, n_zero=net.n_disturb)
        data = apply_inputs(net, pt, data)
        xf = kalman_filter(*discrete_system(net, pt, DT), data, keep_states=True)[1][0].numpy()
    n = net.n_nodes
    T = xf[W:, :n]
    ta = u[W:, 0]
    out = sum((T[:, a] - ta) / p[net.edge_name((a, b))] for a, b in net.edges if b == -1)
    C = np.array([p[f"C_{net.node(k)}"] for k in range(n)])
    store = (C * np.gradient(T, DT, axis=0)).sum(1)
    fl = element_flows(net, p, B, s, e)
    aw = sum(p[f"Aw_{net.node(k)}"] for k in net.solar) * u[W:, 1] if net.solar else 0 * ta
    m = net.n_zones
    ph = float(u[W:, 2 : 2 + m].sum(1).mean())
    flow = {k: float(np.mean(v.sum(1))) for k, v in fl.items()}
    cond = flow["cond"] + flow["condp"]
    dist = flow["rw"] + flow["ou"] + flow["osc"]
    known_in = ph + flow["pg"] + float(np.mean(aw)) + flow["four"] + flow["xw"]
    return {
        "Ph": ph, "solar": float(np.mean(aw)), "loss_amb": float(np.mean(out)),
        "store": float(np.mean(store)), "cond": cond, "four": flow["four"], "xw": flow["xw"],
        "pg": flow["pg"], "dist": dist,
        # what the filter has to inject: stored + lost - known inputs (negative cond = loss)
        "inject": float(np.mean(store)) + float(np.mean(out)) - cond - known_in,
        "hid_share_C": float(C[net.n_zones :].sum() / C.sum()),
    }  # fmt: skip


def physics(net, p: dict) -> dict:
    """Steady-state UA [W/K] of the zone temperature mean for 1 kW spread over the rooms,
    without and with the daily mean conductance of cond / condp, total capacity [kWh/K],
    house time constant C / UA [h], and the cond conductance [W/K]."""
    pt = {k: torch.tensor(v, dtype=torch.float64) for k, v in p.items()}
    with torch.no_grad():
        A, Bm, _ = system(net, pt)
    n, m = net.n_nodes, net.n_zones
    A, Bh = A[:n, :n].numpy(), Bm[:n, 2 : 2 + m].numpy()
    C = np.array([p[f"C_{net.node(k)}"] for k in range(n)])
    zone = [net.heat_node(i) for i in range(m)]
    hour = np.arange(0, 24, 0.25)
    hbar = np.zeros(n)
    for kind in ("cond", "condp"):
        H = conductance(net, p, hour, kind).mean(0)
        for k, i in enumerate(net.zones_of(kind)):
            hbar[zone[i]] += H[k]

    def ua(extra: np.ndarray) -> float:
        try:
            x = np.linalg.solve(-(A - np.diag(extra / C)), Bh.sum(1) / m)  # Ta = 0, 1 kW in all
        except np.linalg.LinAlgError:  # a node without any path to ambient
            return float("nan")
        return 1000.0 / float(np.mean(x[zone]))

    ua0, ua1 = ua(np.zeros(n)), ua(hbar)
    return {"UA_ss": ua0, "UA_ss_tot": ua1, "H_mean": 1000 * float(hbar.sum()),
            "C_tot": float(C.sum()),
            "Aw_sum": float(sum(p[f"Aw_{net.node(k)}"] for k in net.solar)),
            "tau_house": float(C.sum() / (ua1 / 1000))}  # fmt: skip


def error_oracle(net, p: dict, B: dict, tests: dict) -> list[dict]:
    """What the k-step forecast errors on the test windows still contain. Per horizon h and
    room: R^2 of the error on horizon means (t - h, t] of
      people = ihs + window flow (oracle), weather = Ta - T, Ps, wind (known inputs, but
      nonlinear / missing in the model), heat = own Ph and the others' (known input, wrong
      split or efficiency?), all = union; averaged over rooms. Plus the lag-1
      autocorrelation of the one-step errors."""
    y, u, df = B["y"], B["u"], B["df"]
    E = r10.errors_windows(net, p, y, u, [tuple(v) for v in tests.values()])
    o = oracle(B, 0, len(y))  # rows W.. of the series, padded back to the full length
    pad = lambda x: np.pad(x, ((W, 0), (0, 0)))  # noqa: E731
    m = y.shape[1]
    wind = np.repeat(df["wea_vWind"].ffill().fillna(0.0).to_numpy()[:, None], m, 1)
    ph_all = np.repeat(u[:, 2 : 2 + m].sum(1, keepdims=True), m, 1)
    ps = np.repeat(u[:, 1:2], m, 1)
    ang = {f"{sc}{P}": (np.sin if sc == "s" else np.cos)(2 * np.pi * B["hour"] / P)[:, None]
           for P in (24, 12) for sc in "sc"}  # fmt: skip
    reg = {"ihs": pad(o["ihs"]), "wflow": pad(o["wflow"]), "dT": pad(o["dT"]),
           "Ps": ps, "wind": wind, "Ph": u[:, 2 : 2 + m], "Ph_oth": ph_all - u[:, 2 : 2 + m],
           "windT": wind * pad(o["dT"]), **{f"Ps_{k}": ps * v for k, v in ang.items()},
           "clk24s": np.repeat(ang["s24"], m, 1), "clk24c": np.repeat(ang["c24"], m, 1)}  # fmt: skip
    sets = {
        "people": ["ihs", "wflow"],
        "weather": ["dT", "Ps", "wind"],
        "heat": ["Ph", "Ph_oth"],
        "all": ["ihs", "wflow", "dT", "Ps", "wind", "Ph", "Ph_oth"],
        "dT": ["dT"],
        "Ps": ["Ps"],
        "wind": ["wind"],
        "windT": ["windT"],
        "Ph1": ["Ph"],
        "Ps_clock": ["Ps", "Ps_s24", "Ps_c24", "Ps_s12", "Ps_c12"],
        "clock": ["clk24s", "clk24c"],
    }
    rows = []
    for h in HORIZONS:
        cs = {k: np.cumsum(np.nan_to_num(v), 0) for k, v in reg.items()}
        mean = {k: (c - np.roll(c, h, 0)) / h for k, c in cs.items()}  # mean over (t - h, t]
        row = {"h": h}
        for name, keys in sets.items():
            row[f"r2_{name}"] = float(np.nanmean([
                ols_r2(E[h][:, i], np.column_stack([mean[k][:, i] for k in keys]))
                for i in range(m)]))  # fmt: skip
        row["corr_ihs"] = float(np.nanmean([corr(E[h][:, i], mean["ihs"][:, i]) for i in range(m)]))
        row["corr_wflow"] = float(np.nanmean([corr(E[h][:, i], mean["wflow"][:, i]) for i in range(m)]))  # fmt: skip
        row["ac1"] = (float(np.nanmean([corr(E[1][1:, i], E[1][:-1, i]) for i in range(m)]))
                      if h == 1 else np.nan)  # fmt: skip
        rows.append(row)
    return rows


def analyse(src: str, rec_path: str, out: str) -> None:
    rec = json.loads(Path(rec_path).read_text()) if src != "tree" else None
    if src == "tree":  # a tree of a structure search: final structure and parameters
        label, rec_path = rec_path.split("|")
        t = json.loads(Path(rec_path).read_text())
        rec = {"building": e12.stem(rec_path), "variant": label, "tree": rec_path,
               "params": t["params"], "vent": int(re.search(r"vent(\d)", t["path"]).group(1)),
               "scores": {"test": {str(h): t["test"][f"rmse_{h}"] for h in HORIZONS}}}  # fmt: skip
    if src == "tree":
        disturb, augment = (), ()
        build = e12.building
    elif src == "ideas":
        import explore_22_ideas as e22i

        disturb, augment = (), tuple(rec["network"]["augment"])
        if rec["network"]["xw"]:
            models.XW_FEATURES = tuple(rec["network"]["xw"])
        build = e22i.building
    else:
        disturb, augment = SOURCES[src][1][rec["variant"]]
        build = e12.building
    d = json.loads(Path(rec["tree"]).read_text())
    net = network_from_dict(d["network"])
    if src != "tree":  # refits: the plain structure of the tree plus the variant's elements
        net = replace(net, disturb=disturb, augment=augment)
    B = build(rec["tree"], net)
    p = rec["params"]
    a, b = d["train"]
    tw = d["test_windows"]["test"]
    res = {
        "building": rec["building"],
        "variant": rec["variant"],
        "src": src,
        "path": d["path"],
        "vent": rec["vent"],
        "scores": rec["scores"],
        "physics": physics(net, p),
        "rooms": B["rooms"],
        "flows": {},
        "err": error_oracle(net, p, B, d["test_windows"]),
    }
    res["budget"] = energy_budget(net, p, B, a, b)
    res["ceil"] = ceilings(B, a, b, tuple(tw))
    res["UA_bal"] = energy_balance_ua(B, a, b)
    for name, (s, e) in (("train", (a, b)), ("test", tuple(tw))):
        fl = element_flows(net, p, B, s, e)
        o = oracle(B, s, e)
        tot = sum(fl.values())
        sl = slots(B["hour"][s + W : e])
        win_prof = o["win"].mean(1)
        res["flows"][name] = {"all": flow_stats(tot, o)}
        for kind in KINDS:
            if np.abs(fl[kind]).max() > 0:
                res["flows"][name][kind] = flow_stats(fl[kind], o)
        house_q, house_i = tot.sum(1), o["ihs"].sum(1)
        res["flows"][name]["house"] = {
            "corr_ihs": corr(fast(house_q[:, None])[:, 0], fast(house_i[:, None])[:, 0]),
            "q_mean_kW": float(np.nanmean(house_q)), "ihs_mean_kW": float(np.nanmean(house_i)),
            "q_fast_rms_kW": float(np.nanstd(fast(house_q[:, None]))),
            "ihs_fast_rms_kW": float(np.nanstd(fast(house_i[:, None]))),
            "prof_corr_ihs": profile_corr(house_q, house_i, sl),
            "prof_corr_win": profile_corr(house_q, win_prof, sl),
            "prof_corr_win_cond": profile_corr(fl["cond"].sum(1) + fl["condp"].sum(1), win_prof, sl),
            "corr_wflow": corr(fast(house_q[:, None])[:, 0],
                               fast(o["wflow"].sum(1)[:, None])[:, 0])}  # fmt: skip
    e12.write_json(out, res)


def run_job(job: tuple) -> None:
    torch.set_num_threads(1)
    try:
        analyse(*job)
    except Exception:
        e12.write_json(job[-1], {"error": traceback.format_exc(), "job": list(job)})


# %% jobs and report
def aug24_paths(cfg: dict) -> set[str]:
    return {f"{b}.csv" for b in cfg["B"]["sets"]["aug24"]}


def make_jobs(cfg: dict, cache: Path) -> list[tuple]:
    want = aug24_paths(cfg)
    jobs = []
    for src, (srcdir, variants) in SOURCES.items():
        for f in sorted(srcdir.glob("*.json")):
            if "ridge" in f.name:
                continue
            variant = f.stem.split("__")[1]
            if variant not in variants and not (src == "ideas" and not variant.startswith("o_")):
                continue
            rec = json.loads(f.read_text())
            if "error" in rec or Path(rec["tree"]).exists() is False:
                continue
            if Path(json.loads(Path(rec["tree"]).read_text())["path"]).name not in want:
                continue
            out = cache / f"{src}__{f.stem}.json"
            if not out.exists():
                jobs.append((src, str(f), str(out)))
    return jobs


def tree_jobs(cfg: dict, cache: Path, runs: list[str]) -> list[tuple]:
    """Final trees of search runs (label = "<run number>:<tree name>") for the aug24 buildings."""
    want = aug24_paths(cfg)
    jobs = []
    for run in runs:
        num = Path(run).name.split("_")[2]
        for f in sorted(Path(run, "trees").glob("*.json")):
            t = json.loads(f.read_text())
            if not t.get("done") or Path(t["path"]).name not in want:
                continue
            label = f"{num}:{'plain' if t['name'].startswith('fin_') else t['name']}"
            out = cache / f"tree__{label.replace(':', '-')}__{e12.stem(str(f))}.json"
            if not out.exists():
                jobs.append(("tree", f"{label}|{f}", str(out)))
    return jobs


def main() -> None:
    cfg = load_config(sys.argv[1])
    argv = sys.argv[2:]
    trees = []
    while "--trees" in argv:
        trees.append(argv.pop(argv.index("--trees") + 1))
        argv.remove("--trees")
    if "--ideas" in argv:  # run dir of explore_22_ideas.py: analyse its fits as well
        SOURCES["ideas"] = (Path(argv.pop(argv.index("--ideas") + 1)) / "cache", {})
    args = [a for a in argv if not a.startswith("--")]
    run = Path(args[0]) if args else make_run_dir({**cfg, "name": "22_absorb"})
    cache = run / "cache"
    cache.mkdir(exist_ok=True)
    if "--report" not in sys.argv:
        jobs = [] if "--only-trees" in argv else make_jobs(cfg, cache)
        jobs += tree_jobs(cfg, cache, trees)
        n = min(safe_workers(6), 6)
        print(f"{run}: {len(jobs)} analyses, {n} workers", flush=True)
        with mp.get_context("spawn").Pool(n) as pool:
            for _ in pool.imap_unordered(run_job, jobs):
                pass
    if "--only-trees" not in argv:
        from analyse_22_absorb import report  # noqa: E402

        report(run)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"{time.time() - t0:.0f} s")
