# %% [markdown]
# NEST/UMAR full comparison with Di Natale et al. 2022 (PCNN), notes/19. Data, sequences
# and the paper protocol as in scripts/explore_13_nest.py (read with pandas only).
#
# Protocol: one model for both seasons (as the paper's PCNN), trained on all data before
# the paper's validation split (heating rows from the first heating validation sequence
# on, cooling rows from the first cooling validation sequence on are never used for
# fitting); scored on the paper's validation sequences (3-day, stride 1 h, last 20% per
# season) for both bedrooms, MAE at 1/6/12/24/48/72 h.
#
# Two neighbour settings:
# - joint: zones 274, 272, 273 (living room, no power) forecast together (harsher);
# - nbr:   zones 274, 272, the measured living-room temperature T_273 is a known input
#          over the horizon (augment element "nbr", as the paper's models).
# Models per setting: plain structure search (run-12/15 protocol, kstep_w, val_loss) on a
# one-year search window + refit on all training data; the same search with four/cond as
# moves ("aug"); rw+osc added to both final structures and refitted ("+rwosc"). Single-zone
# references per bedroom (Ti, TiTe, with/without nbr; Ti+nbr = the paper's 2R1C).
# Scoring modes: "hist" (Kalman filter over all data before the origin, our normal use)
# and "warm3h" (filter only over the 12 warm-start steps, the PCNN's information).
#
# Run: python scripts/explore_15_nest_full.py init [--smoke]          -> run dir
#      python scripts/explore_15_nest_full.py search <run> <setting> <variant>
#      python scripts/explore_15_nest_full.py elements <run> <setting> <variant>
#      python scripts/explore_15_nest_full.py single <run>
#      python scripts/explore_15_nest_full.py score <run>

# %%
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import explore_13_nest as n13  # noqa: E402  (loader, paper sequences)

from rcfit.augment import _fill  # noqa: E402
from rcfit.discover import (  # noqa: E402
    SearchConfig,
    discover,
    search_inputs,
    select_inputs,
    with_elements,
)
from rcfit.evaluate import kstep_forecasts, simulation_errors  # noqa: E402
from rcfit.fit import fit_ml  # noqa: E402
from rcfit.init import signature_init, with_disturbance_defaults  # noqa: E402
from rcfit.models import Network, network_from_dict, parse_network  # noqa: E402
from rcfit.runs import make_run_dir  # noqa: E402

# nbr274 / nbr272: one bedroom with the measured living room, as the paper's models
ROOMS = {"joint": ("274", "272", "273"), "nbr": ("274", "272"), "nbr274": ("274",),
         "nbr272": ("272",)}  # fmt: skip
SCORED = ("274", "272")  # zones z0, z1 in both settings
WARM, MAX_LEN = n13.WARM, n13.MAX_LEN
HZ = list(range(4, MAX_LEN + 1, 4))  # hourly horizons (steps)
PAPER_H = n13.PAPER_H
# MAE [K] at 1/6/12/24/48/72 h. Tab. 2: best PCNN and RC on the paper's bedroom; Figs. 9-11:
# seed means read off the plots (+-0.02 K)
PAPER = {
    "paper RC 2R1C (Tab. 2)": [0.19, 0.58, 0.78, 0.93, 1.30, 1.48],
    "paper PCNN best seed (Tab. 2)": [0.31, 0.55, 0.66, 0.77, 0.88, 0.88],
    "paper PCNN 6-seed mean (Fig. 9)": [0.43, 0.60, 0.73, 0.82, 0.91, 0.90],
    "paper LSTM 5-seed mean (Fig. 11)": [0.52, 0.76, 0.85, 0.90, 0.89, 0.85],
}
PAPER_OTHER = {
    "paper PCNN other bedroom, 5-seed mean (Fig. 10)": [0.53, 0.78, 0.91, 1.01, 1.16, 1.31]
}
CFG = {
    "name": "15_nest_full", "seed": 0, "dt": 0.25,
    "search_window": ["2019-10-01", "2020-10-01"],  # one year, both seasons
    "val_warmup_days": 2,
    "fit_kwargs": {"chunk": 672, "warmup": 192, "max_iter": 60, "bounds": "wide",
                   "kstep_stride": 16, "loss": "kstep_w"},
    "final_fit": {"max_iter": 200, "kstep_stride": 8},
    "elements_fit": {"max_iter": 100, "kstep_stride": 16},
    "elements": ["rw", "osc"],
    "search": {"max_steps": 25, "alpha": 0.01, "min_rel_improve": 0.01, "val_horizon": 96,
               "init": "signature", "cold_start": "winner", "floor_moves": True,
               "exclude_moves": ["hidden"], "extra_hidden": 3, "phys_prune_R": 1000.0,
               "phys_prune_every": 3, "phys_prune_at": ["start"], "screen_iter": 15,
               "top_frac": 0.3, "top_k": 3, "criterion": "val_loss", "start": "full",
               "phases": ["forward"]},
    "variants": {"plain": [], "aug": ["four", "cond"]},
}  # fmt: skip
SMOKE = {"search_window": ["2020-11-01", "2020-11-22"], "final_rows": 4032,
         "fit_kwargs": {"max_iter": 3}, "final_fit": {"max_iter": 3},
         "elements_fit": {"max_iter": 2}, "search": {"max_steps": 1, "screen_iter": 2},
         "n_seq": 40}  # fmt: skip


def data_dir() -> Path:
    return Path(os.environ["RCFIT_DATA"]).parent / "dataset_ext" / "nest_umar"


def load_cfg(run: Path) -> dict:
    return yaml.safe_load((run / "config.yaml").read_text())


# %% data
def prepare(cfg: dict) -> dict:
    """Data frame, validation sequences (full 3-day) per bedroom, the training cut."""
    df = n13.load_umar(data_dir())
    seqs = {}
    for r in SCORED:
        s = n13.sequences(df, r)
        s = s[s["val"] & (s["end"] - s["start"] >= WARM + MAX_LEN)].reset_index(drop=True)
        seqs[r] = s.head(cfg["n_seq"]) if cfg.get("n_seq") else s
    # first validation sequence of each season over both rooms (from the full set)
    full = pd.concat([n13.sequences(df, r) for r in SCORED])
    full = full[full["val"]]
    cuts = {k: int(full[full["season"] == k]["start"].min()) for k in ("heating", "cooling")}
    case = df["Case"].to_numpy()
    t = np.arange(len(df))
    # training rows: before the heating cut, plus cooling rows before the cooling cut
    train = (t < cuts["heating"]) | ((t < cuts["cooling"]) & (case < 0))
    end = cuts["cooling"]  # nothing after this row is used for fitting
    return {"df": df, "seqs": seqs, "cuts": cuts, "train": train, "end": end}


def setting_data(df: pd.DataFrame, setting: str) -> tuple[np.ndarray, np.ndarray, tuple]:
    """y (T, m), u with every column a candidate can use (base, clock, cond, Tn), names."""
    rooms = ROOMS[setting]
    y, u = n13.to_yu(df, rooms)
    hour = (df.index.hour + df.index.minute / 60).to_numpy(float)
    m = len(rooms)
    if setting.startswith("nbr"):
        tn = df["T_273"].to_numpy(float)
        y[np.isnan(tn)] = np.nan
    ux, names = search_inputs(m, ("four", "cond"), y, u, hour)
    if setting.startswith("nbr"):
        ux, names = np.hstack([ux, _fill(tn)[:, None]]), (*names, "Tn")
    return y, ux, names


def masked(y: np.ndarray, train: np.ndarray) -> np.ndarray:
    yt = y.copy()
    yt[~train] = np.nan
    return yt


def nbr_elements(setting: str, m: int) -> tuple[str, ...]:
    return tuple(f"nbr@z{i}" for i in range(m)) if setting.startswith("nbr") else ()


# %% fits
def run_search(run: Path, setting: str, variant: str) -> None:
    cfg = load_cfg(run)
    P = prepare(cfg)
    df, end = P["df"], P["end"]
    y, u, names = setting_data(df, setting)
    yt = masked(y, P["train"])
    a, b = (int(df.index.searchsorted(pd.Timestamp(x))) for x in cfg["search_window"])
    w = cfg["val_warmup_days"] * 96
    search = {**cfg["search"]}
    for k in ("exclude_moves", "phys_prune_at", "phases"):
        search[k] = tuple(search[k])
    scfg = SearchConfig(dt=cfg["dt"], val_warmup=w, n_workers=1, inputs=names,
                        aug_start=nbr_elements(setting, len(ROOMS[setting])),
                        aug_moves=tuple(cfg["variants"][variant]),
                        fit_kwargs=dict(cfg["fit_kwargs"]), **search)  # fmt: skip
    vend = min(end, b + 30 * 96) if cfg.get("n_seq") else end
    t0 = time.time()
    log = open(run / f"log_{setting}_{variant}.txt", "w")  # noqa: SIM115

    def say(msg: str) -> None:
        print(msg, file=log, flush=True)

    def partial(r: dict) -> None:  # the model after each step (a stopped search can be refitted)
        keep = {k: r[k] for k in ("network", "describe", "params")}
        save_fit(run, f"partial_{setting}_{variant}", {**keep, "seconds": time.time() - t0})

    res = discover(yt[a:b], u[a:b], yt[b - w : vend], u[b - w : vend], scfg, say, partial)
    t_search = time.time() - t0
    net = network_from_dict(res["network"])
    final = refit(net, res["params"], yt, u, names, end, cfg, "final_fit")
    say(f"final: {net.describe()} loss {final['loss']:.4g} ({final['seconds']:.0f} s)")
    out = {"setting": setting, "variant": variant, "network": asdict(net),
           "describe": net.describe(), "params": final["params"],
           "params_search": res["params"], "seconds_search": t_search,
           "seconds_final": final["seconds"], "final_loss": final["loss"],
           "path": [s.get("accepted") for s in res["steps"]],
           "candidates": sum(len(s.get("candidates", [])) for s in res["steps"])}  # fmt: skip
    save_fit(run, f"{setting}_{variant}", out)


def refit(net, init, yt, u, names, end, cfg, which: str) -> dict:
    rows = cfg.get("final_rows")
    lo = end - rows if rows else 0
    kw = {**cfg["fit_kwargs"], **cfg[which]}
    t0 = time.time()
    r = fit_ml(net, yt[lo:end], select_inputs(net, u[lo:end], names), init, dt=cfg["dt"], **kw)
    return {"params": r.params, "loss": r.loss, "seconds": time.time() - t0}


def run_elements(run: Path, setting: str, variant: str) -> None:
    """The final structure of a search with rw+osc added, refitted on all training data."""
    cfg = load_cfg(run)
    P = prepare(cfg)
    base = json.loads((run / "fits" / f"{setting}_{variant}.json").read_text())
    net = with_elements(network_from_dict(base["network"]), tuple(cfg["elements"]))
    y, u, names = setting_data(P["df"], setting)
    init = with_disturbance_defaults(net, base["params"])
    r = refit(net, init, masked(y, P["train"]), u, names, P["end"], cfg, "elements_fit")
    out = {**base, "variant": f"{variant}+rwosc", "network": asdict(net),
           "describe": net.describe(), "params": r["params"], "final_loss": r["loss"],
           "seconds_elements": r["seconds"]}  # fmt: skip
    save_fit(run, f"{setting}_{variant}+rwosc", out)


SINGLE = {  # name: (edges, heat, nbr)
    "Ti": (["z0-amb"], None, False),
    "TiTe": (["z0-h0", "h0-amb"], None, False),
    "Ti+nbr (2R1C)": (["z0-amb"], None, True),
    "TiTe+nbr": (["z0-h0", "h0-amb"], None, True),
}


def run_single(run: Path) -> None:
    """Single-zone models per bedroom on all training data (kstep_w; Ti+nbr also nll)."""
    cfg = load_cfg(run)
    P = prepare(cfg)
    y, u, names = setting_data(P["df"], "nbr")  # zones 274, 272; Tn = T_273
    yt, end = masked(y, P["train"]), P["end"]
    out = []
    for i, room in enumerate(SCORED):
        cols = [0, 1, 2 + i, names.index("Tn")]
        yy, uu = yt[:, [i]], u[:, cols]
        for name, (edges, heat, nb) in SINGLE.items():
            net = parse_network(1, edges, ["z0"], heat)
            if nb:
                net = with_elements(net, ("nbr@z0",))
            un = uu if nb else uu[:, :3]
            init = signature_init(net, yy[:end], un[:end], cfg["dt"])[0]
            for loss in ("kstep_w", "nll") if name.startswith("Ti+nbr") else ("kstep_w",):
                r = refit(net, init, yy, un, net.inputs, end,
                          {**cfg, "fit_kwargs": {**cfg["fit_kwargs"], "loss": loss}},
                          "final_fit")  # fmt: skip
                out.append({"room": room, "model": f"1-zone {name} {loss}",
                            "network": asdict(net), "params": r["params"],
                            "seconds_final": r["seconds"], "final_loss": r["loss"]})  # fmt: skip
                print(room, name, loss, f"{r['seconds']:.0f} s", flush=True)
    save_fit(run, "single", {"fits": out})


def save_fit(run: Path, name: str, out: dict) -> None:
    (run / "fits").mkdir(exist_ok=True)
    (run / "fits" / f"{name}.json").write_text(json.dumps(out, default=float, indent=1))


# %% scoring
def models(run: Path) -> list[dict]:
    """Every fitted model: name, setting, net, params, zone of each scored room."""
    out = []
    for f in sorted(x for x in (run / "fits").glob("*.json") if not x.stem.startswith("partial")):
        d = json.loads(f.read_text())
        if f.stem == "single":
            for s in d["fits"]:
                out.append({"name": s["model"], "setting": "single", "room": s["room"],
                            "net": network_from_dict(s["network"]), "params": s["params"],
                            "seconds": s["seconds_final"]})  # fmt: skip
            continue
        sec = sum(d.get(k, 0.0) for k in ("seconds_search", "seconds_final", "seconds_elements"))
        out.append({"name": f"{d['setting']} {d['variant']}", "setting": d["setting"],
                    "room": None, "net": network_from_dict(d["network"]),
                    "params": d["params"], "seconds": sec, "describe": d["describe"]})  # fmt: skip
    return out


def model_data(mod: dict, data: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """y, u (net's own columns) and the zone of each scored room for one model."""
    if mod["setting"] == "single":
        y, u, names = data["nbr"]
        i = SCORED.index(mod["room"])
        cols = [0, 1, 2 + i, names.index("Tn")]
        uu = u[:, cols] if "nbr" in mod["name"] else u[:, cols[:3]]
        return y[:, [i]], uu, i
    y, u, names = data[mod["setting"]]
    return y, select_inputs(mod["net"], u, names), None


def errors_hist(net, params, y, u, seq: pd.DataFrame, zone: int, dt: float) -> np.ndarray:
    """(n_seq, len(HZ)) forecast errors of `zone`, filter over all data before the origin."""
    lo = int(seq["start"].min()) - 14 * 96
    hi = int(seq["end"].max()) + 1
    starts, fc = kstep_forecasts(net, params, y[lo:hi], u[lo:hi], dt, HZ)
    pos = np.searchsorted(starts + lo, seq["start"].to_numpy() + WARM - 1)
    o = seq["start"].to_numpy() + WARM - 1
    return np.stack([fc[h][pos, zone] - y[o + h, zone] for h in HZ], 1)


def errors_warm(net, params, y, u, seq: pd.DataFrame, zone: int, dt: float) -> np.ndarray:
    """As errors_hist, but the filter starts at the sequence start (12 warm-up steps)."""
    rows = []
    for s in seq["start"].to_numpy():
        e = simulation_errors(net, params, y[s : s + WARM + MAX_LEN], u[s : s + WARM + MAX_LEN],
                              dt, WARM - 1)  # fmt: skip
        rows.append(e[HZ, zone])
    return np.array(rows)


def score(run: Path) -> None:
    cfg = load_cfg(run)
    P = prepare(cfg)
    df = P["df"]
    data = {s: setting_data(df, s) for s in ROOMS}
    rows, cost = [], []
    for mod in models(run):
        y, u, zone_single = model_data(mod, data)
        rooms = [mod["room"]] if mod["room"] else ROOMS[mod["setting"]][:2]
        for room in rooms:
            zone = 0 if zone_single is not None else ROOMS[mod["setting"]].index(room)
            seq = P["seqs"][room]
            for mode, fn in (("hist", errors_hist), ("warm3h", errors_warm)):
                t0 = time.time()
                E = fn(mod["net"], mod["params"], y, u, seq, zone, cfg["dt"])
                sec = (time.time() - t0) / len(seq)
                if mode == "warm3h":
                    cost.append({"model": mod["name"], "room": room, "s_per_forecast": sec})
                for season in ("heating", "cooling", "pooled"):
                    k = (seq["season"] == season).to_numpy() if season != "pooled" else slice(None)
                    for j, h in enumerate(HZ):
                        e = E[k, j]
                        rows.append({"model": mod["name"], "room": room, "mode": mode,
                                     "season": season, "h": h, "mae": np.mean(np.abs(e)),
                                     "rmse": np.sqrt(np.mean(e**2)), "n": len(e)})  # fmt: skip
            print(f"scored {mod['name']} {room}", flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(run / "scores.csv", index=False)
    write_tables(run, S, models(run), pd.DataFrame(cost), P)
    figures(run, S)


# %% cost
def n_flops(net: Network) -> tuple[int, int]:
    """(states, flops per forecast step): x <- Ad x + Bd u."""
    n, q = net.n_states, len(net.inputs)
    return n, 2 * n * n + 2 * n * q


def pcnn_cost() -> dict:
    """Parameter count and CPU time of a module with the paper's PCNN sizes (Sec. 4.2:
    encoder 2x128, LSTM 2x512, decoder 2x128; inputs D + solar + weekday + month and
    time of day as sin/cos = 7; learned initial states). Random weights, timing only."""
    torch.manual_seed(0)
    enc = torch.nn.Sequential(torch.nn.Linear(7, 128), torch.nn.ReLU(), torch.nn.Linear(128, 128))
    lstm = torch.nn.LSTM(128, 512, num_layers=2, batch_first=True)
    norm = torch.nn.LayerNorm(512)
    lin, relu = torch.nn.Linear, torch.nn.ReLU
    dec = torch.nn.Sequential(lin(512, 128), relu(), lin(128, 128), relu(), lin(128, 1))
    mods = [enc, lstm, norm, dec]
    n_par = sum(p.numel() for m in mods for p in m.parameters()) + 2 * 2 * 512 + 4  # h0, c0, abcd
    x = torch.randn(1, 1, 7)
    with torch.no_grad():
        t0 = time.time()
        for _ in range(5):
            h = None
            for _ in range(WARM + MAX_LEN):  # recursive: one step at a time (D feeds back)
                o, h = lstm(enc(x), h)
                dec(norm(o))
        sec = (time.time() - t0) / 5
    return {"params": n_par, "flops_step": 2 * n_par, "s_per_forecast": sec}


# %% tables and figures
def md(df: pd.DataFrame, fmt: str = "{:.2f}") -> str:
    return n13.md(df, fmt)


def at_paper_h(S: pd.DataFrame, room: str, mode: str, season: str, stat: str = "mae"):
    g = S[(S["room"] == room) & (S["mode"] == mode) & (S["season"] == season)]
    t = g[g["h"].isin(PAPER_H)].pivot(index="model", columns="h", values=stat)
    t.columns = [PAPER_H[h] for h in t.columns]
    return t.sort_values("72 h")


def write_tables(run: Path, S, mods: list[dict], cost: pd.DataFrame, P: dict) -> None:
    cfg = load_cfg(run)
    pc = pcnn_cost()
    cuts = {k: str(P["df"].index[v]) for k, v in P["cuts"].items()}
    n_seq = {r: s.groupby("season").size().to_dict() for r, s in P["seqs"].items()}
    lines = [f"# NEST/UMAR vs Di Natale et al. 2022 ({run.name})\n",
             f"Validation: the paper's 3-day sequences (last 20% per season), per room {n_seq}. "
             f"Training: all rows before {cuts['heating']} (heating) / {cuts['cooling']} "
             "(cooling). hist = filter over all past data, warm3h = filter over the 12 "
             "warm-start steps only (the PCNN's information).\n"]  # fmt: skip
    paper = pd.DataFrame(PAPER, index=list(PAPER_H.values())).T
    other = pd.DataFrame(PAPER_OTHER, index=list(PAPER_H.values())).T
    for room, ref in (("274", paper), ("272", other)):
        for mode in ("hist", "warm3h"):
            t = pd.concat([at_paper_h(S, room, mode, "pooled"), ref])
            lines += [f"\n## Room {room}, MAE [K], {mode}, pooled\n", md(t)]
    for room in SCORED:
        for season in ("heating", "cooling"):
            t = at_paper_h(S, room, "hist", season)
            lines += [f"\n## Room {room}, MAE [K], hist, {season}\n", md(t)]
    t = pd.concat(
        [at_paper_h(S, r, "hist", "pooled", "rmse").add_prefix(f"{r} ") for r in SCORED], axis=1
    )
    lines += ["\n## RMSE [K], hist, pooled\n", md(t)]
    # normalised MSE proxy of the paper's loss tables (0.1-0.9 min-max scaling of the room
    # temperature; mean over hourly horizons of the 3-day sequences)
    span = {r: float(P["df"][f"T_{r}"].max() - P["df"][f"T_{r}"].min()) for r in SCORED}
    nm = S[(S["mode"] == "hist") & (S["season"] == "pooled")].copy()
    nm["nmse"] = (nm["rmse"] * 0.8 / nm["room"].map(span)) ** 2 * 1e3
    t = nm.groupby(["model", "room"])["nmse"].mean().unstack("room")
    lines += ["\n## Normalised validation MSE x 1e3 (proxy of the paper's Tab. 1/4/5; paper: "
              "PCNN mean 1.78, LSTM mean 2.10, PCNN other bedroom 2.46)\n", md(t)]  # fmt: skip
    # cost
    c = cost.groupby("model")["s_per_forecast"].mean()
    rows = []
    for m in mods:
        if m["name"] in [r["model"] for r in rows]:
            continue
        n, fl = n_flops(m["net"])
        rows.append({"model": m["name"], "states": n, "params": len(m["net"].params),
                     "flops/step": fl, "flops/forecast": fl * (WARM + MAX_LEN),
                     "ms/forecast": 1e3 * c.get(m["name"], np.nan),
                     "fit core-h": m["seconds"] / 3600})  # fmt: skip
    rows.append({"model": "PCNN (paper sizes, our module)", "states": 2 * 2 * 512,
                 "params": pc["params"], "flops/step": pc["flops_step"],
                 "flops/forecast": pc["flops_step"] * (WARM + MAX_LEN),
                 "ms/forecast": 1e3 * pc["s_per_forecast"], "fit core-h": np.nan})  # fmt: skip
    t = pd.DataFrame(rows).set_index("model")
    lines += ["\n## Cost (one CPU thread; ms/forecast: warm3h incl. discretisation, "
              "12-step filter, 288 steps)\n", md(t, "{:.3g}")]  # fmt: skip
    lines += ["\n## Structures\n"] + [f"- {m['name']}: {m.get('describe', m['net'].describe())}"
                                      for m in mods if m["setting"] != "single"]  # fmt: skip
    lines += [f"\nSearch window {cfg['search_window']}, fit kwargs {cfg['fit_kwargs']}."]
    (run / "tables.md").write_text("\n".join(lines) + "\n")
    pd.DataFrame(rows).to_csv(run / "cost.csv", index=False)


def figures(run: Path, S: pd.DataFrame) -> None:
    """MAE vs horizon (both bedrooms, ours vs the paper) and per season (hist vs warm3h).
    One fixed colour per model in all panels; the paper's curves dashed with markers."""
    hours = np.array(HZ) / 4
    pooled = S[(S["season"] == "pooled") & (S["mode"] == "hist")]
    names = pooled[pooled["h"] == MAX_LEN].groupby("model")["mae"].mean().sort_values().index
    cmap = plt.get_cmap("tab20")
    color = {n: cmap(i % 20) for i, n in enumerate(names)}
    paper_c = ["black", "dimgray", "darkgray", "saddlebrown"]
    ph = [int(x.split()[0]) for x in PAPER_H.values()]

    def curve(room: str, season: str, mode: str, name: str) -> pd.DataFrame:
        return S[(S["room"] == room) & (S["season"] == season) & (S["mode"] == mode)
                 & (S["model"] == name)]  # fmt: skip

    fig, axes = plt.subplots(1, 2, figsize=(14, 7.5), sharey=True)
    for ax, room, ref in ((axes[0], "274", PAPER), (axes[1], "272", PAPER_OTHER)):
        for name in names:
            g = curve(room, "pooled", "hist", name)
            if len(g):
                multi = "1-zone" not in name
                ax.plot(hours, g["mae"], color=color[name], lw=2 if multi else 1.2,
                        ls="-" if multi else "-.", label=name)  # fmt: skip
        for (name, v), c in zip(ref.items(), paper_c, strict=False):
            ax.plot(ph, v, "o--", color=c, ms=5, lw=1.5, label=name)
        ax.set_title(f"room {room}: MAE, pooled seasons (ours: filter over the past)")
        ax.set_xlabel("hours ahead")
        ax.set_xticks(ph)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    axes[0].set_ylabel("MAE [K]")
    fig.tight_layout()
    fig.savefig(run / "mae_vs_horizon.png", dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey="row")
    for r, room in enumerate(SCORED):
        for c, season in enumerate(("heating", "cooling")):
            ax = axes[r, c]
            for name in names:
                for mode, ls in (("hist", "-"), ("warm3h", ":")):
                    g = curve(room, season, mode, name)
                    if len(g):
                        ax.plot(hours, g["mae"], ls=ls, color=color[name],
                                label=f"{name} ({mode})")  # fmt: skip
            ax.set_title(f"room {room}, {season} (solid: hist, dotted: warm3h)")
            ax.set_xticks(ph)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=5, ncol=2, loc="upper left")
        axes[r, 0].set_ylabel("MAE [K]")
    for ax in axes[1]:
        ax.set_xlabel("hours ahead")
    fig.tight_layout()
    fig.savefig(run / "mae_per_season.png", dpi=130)
    plt.close(fig)


# %%
if __name__ == "__main__":
    torch.set_num_threads(1)
    cmd = sys.argv[1]
    if cmd == "init":
        cfg = {**CFG, "data_dir": str(data_dir())}
        if "--smoke" in sys.argv:
            cfg = {**cfg, **{k: ({**cfg[k], **v} if isinstance(v, dict) else v)
                             for k, v in SMOKE.items()}, "name": "15_nest_smoke"}  # fmt: skip
        run = make_run_dir(cfg)
        print(run)
    else:
        run = Path(sys.argv[2])
        if cmd == "search":
            run_search(run, sys.argv[3], sys.argv[4])
        elif cmd == "elements":
            run_elements(run, sys.argv[3], sys.argv[4])
        elif cmd == "single":
            run_single(run)
        elif cmd == "score":
            score(run)
