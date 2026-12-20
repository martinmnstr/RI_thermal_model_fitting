# %% [markdown]
# Residual analysis of the run 09 final models (12 buildings: 6 vent1, 6 vent0, roo 1/2/3).
# R1 structure of one-step innovations and k-step forecast errors (fixed fitted params).
# R2 oracle refits with internal gains (ihs) and window opening as known inputs.
# R3 post-hoc ML correction of the k-step error (ridge / small MLP; per building and
#    leave-one-building-out) with a feature ablation.
# The oracle inputs need extra B columns with fitted gains; rcfit has no such input, so
# this script patches `discrete_system` in rcfit.fit / rcfit.evaluate (see `NetX`).
# Run: uv run python scripts/explore_10_residuals.py runs/<date>_09_day
# Writes <run>/analysis/residuals/{tables.md, *.csv, *.png, cache/}.

# %%
import json
import multiprocessing as mp
import os
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import rcfit.evaluate
import rcfit.fit
from rcfit.data import internal_gains, load_building, model_data, zones
from rcfit.evaluate import kstep_forecasts
from rcfit.fit import WIDE_BOUNDS, fit_ml
from rcfit.models import Network, discretize, network_from_dict, system

DT, W = 0.25, 192  # hours per step; test warm-up steps (2 days)
HORIZONS = [1, 4, 24, 96]
H_ML = [4, 24, 96]
LAB = {1: "15min", 4: "1h", 24: "6h", 96: "24h"}
N_PROC = 6
SEED = 0
SPANS = {"all": slice(W, None), "heat1": slice(304 * 96, 455 * 96)}  # heat1: Nov-Mar, year 1
warnings.filterwarnings("ignore", category=RuntimeWarning)


# %% oracle model: extra known inputs per zone (ihs [kW], window term [K]) with fitted gains
@dataclass(frozen=True)
class NetX(Network):
    """Network with extra per-zone inputs entering the zone air node, u = [Ta, Ps, Ph...,
    X1_z0..X1_zm-1, X2_z0...]. Gain parameters `<kind>_z<i>` (Gi: ihs gain, -;
    Gw: window conductance, kW/K per unit opening)."""

    extra: tuple[str, ...] = ()

    @property
    def params(self) -> tuple[str, ...]:
        zs = range(self.n_zones)
        return (*super().params, *(f"{k}_{self.node(i)}" for k in self.extra for i in zs))


def discrete_system_x(net: Network, p: dict, dt: float):
    A, B, sigma = system(net, p)
    m, n = net.n_zones, net.n_states
    for kind in getattr(net, "extra", ()):
        g = torch.stack([p[f"{kind}_{net.node(i)}"] / p[f"C_{net.node(i)}"] for i in range(m)])
        B = torch.cat([B, torch.cat([torch.diag(g), g.new_zeros(n - m, m)])], dim=1)
    Ad, Bd, Qd = discretize(A, B, sigma, dt)
    r = torch.stack([p[f"e_{net.node(i)}"] for i in range(m)]) ** 2
    return Ad, Bd, Qd, r


rcfit.fit.discrete_system = discrete_system_x  # also used by fit_ml / kstep_forecasts
rcfit.evaluate.discrete_system = discrete_system_x
BOUNDS = {**WIDE_BOUNDS, "Gi": (1e-2, 10.0), "Gw": (1e-4, 10.0)}
FIT = dict(chunk=672, warmup=192, max_iter=200, loss="kstep_w", kstep_stride=8)


def stem_id(path: str) -> str:
    return re.search(r"Use\d+", path).group(0)


def select(run: Path) -> list[Path]:
    """2 buildings per (vent, roo) cell from the finished main_* trees (seeded)."""
    rows = []
    for p in sorted((run / "trees").glob("*.json")):
        d = json.loads(p.read_text())
        if d.get("name", "").startswith("main") and d["done"]:
            v, r = re.search(r"vent(\d)", d["path"]).group(1), re.search(r"roo(\d)", d["path"])
            rows.append({"tree": p, "vent": int(v), "roo": int(r.group(1))})
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(SEED)
    out = []
    for _, g in df.groupby(["vent", "roo"]):
        out += list(rng.choice(g["tree"].to_numpy(), 2, replace=False))
    return out


def errors_full(net: Network, params: dict, y: np.ndarray, u: np.ndarray) -> dict[int, np.ndarray]:
    """E[h] (T, m): y[t] - forecast of y[t] made at t - h (NaN where undefined); filter
    run over the whole series from the first step. E[1] = one-step innovations."""
    starts, fc = kstep_forecasts(net, params, y, u, DT, HORIZONS)
    out = {}
    for h, f in fc.items():
        e = np.full(y.shape, np.nan)
        e[starts + h] = y[starts + h] - f
        out[h] = e
    return out


def errors_windows(net, params, y, u, segs: list[tuple[int, int]]) -> dict[int, np.ndarray]:
    """As `errors_full`, but the filter restarts at each segment start (states re-set as in
    the test scoring) and only forecasts from s + W on are kept."""
    out = {h: np.full(y.shape, np.nan) for h in HORIZONS}
    for s, e in segs:
        st, fc = kstep_forecasts(net, params, y[s:e], u[s:e], DT, HORIZONS, warmup=W)
        for h, f in fc.items():
            out[h][s + st + h] = y[s:e][st + h] - f
    return out


def rolling_segments(T: int, weeks: int = 4) -> list[tuple[int, int]]:
    L = weeks * 7 * 96
    return [(max(k * L - W, 0), min((k + 1) * L, T)) for k in range(int(np.ceil(T / L)))]


def window_scores(net, params, y, u, tests: dict) -> dict:
    """RMSE per horizon (mean over zones) per test window, as rcfit.experiment.score."""
    out = {}
    for name, (s, e) in tests.items():
        st, fc = kstep_forecasts(net, params, y[s:e], u[s:e], DT, HORIZONS, warmup=W)
        out[name] = {
            h: float(np.mean(np.sqrt(np.nanmean((f - y[s:e][st + h]) ** 2, axis=0))))
            for h, f in fc.items()
        }
    return out


def oracle_inputs(df: pd.DataFrame, rooms: list[str], u: np.ndarray, y_tr: np.ndarray):
    """ihs per room [kW] and window term win * (Ta - mean room T in training) [K]."""
    ihs = internal_gains(df, rooms).to_numpy(float)
    win = np.column_stack([df[f"{r}_win"].fillna(0.0).to_numpy(float) for r in rooms])
    return ihs, win * (u[:, :1] - np.nanmean(y_tr, axis=0))


# %% stage 1 (per building, in a worker): errors over the whole series + oracle refits
def stage1(tree_path: str, cache: str, fits: bool = True) -> dict:
    torch.set_num_threads(1)
    d = json.loads(Path(tree_path).read_text())
    df = load_building(d["path"])
    y, u, rooms = model_data(df)
    u = pd.DataFrame(u).ffill().fillna(0.0).to_numpy()
    assert rooms == d["rooms"]
    net, params = network_from_dict(d["network"]), d["params"]
    a, b = d["train"]
    tests = {k: tuple(v) for k, v in d["test_windows"].items()}
    E = errors_windows(net, params, y, u, rolling_segments(len(y)))  # R1
    F = errors_full(net, params, y, u)  # one filter pass over 3 years (comparison)
    c = d["val_end"]
    Etr = errors_windows(net, params, y, u, [(a - W, c)])  # R3 train origins
    Ete = errors_windows(net, params, y, u, list(tests.values()))  # R3 test origins
    np.savez(Path(cache) / f"{stem_id(d['path'])}.npz",
             **{f"{k}{h}": x[h] for k, x in (("E", E), ("F", F), ("Etr", Etr), ("Ete", Ete))
                for h in HORIZONS})  # fmt: skip
    if not fits:
        return {"rows": []}
    ihs, wterm = oracle_inputs(df, rooms, u, y[a:b])
    m = len(rooms)
    rows = []
    variants = {
        "orig": (net, u, None),
        "refit": (net, u, {}),
        "ihs": (NetX(**vars(net), extra=("Gi",)), np.hstack([u, ihs]), {"Gi": 1.0}),
        "ihs_win": (
            NetX(**vars(net), extra=("Gi", "Gw")),
            np.hstack([u, ihs, wterm]),
            {"Gi": 1.0, "Gw": 0.02},
        ),
    }
    for name, (nx, ux, extra) in variants.items():
        t0 = time.time()
        p = dict(params)
        info = {}
        if extra is not None:
            for k, v in extra.items():
                p.update({f"{k}_z{i}": v for i in range(m)})
            res = fit_ml(nx, y[a:b], ux[a:b], p, dt=DT, bounds=BOUNDS, **FIT)
            p = res.params
            info = {"converged": res.converged, "n_iter": res.n_iter, "at_bound": res.at_bound}
            for k in extra:
                info[f"{k}_mean"] = float(np.mean([p[f"{k}_z{i}"] for i in range(m)]))
        for win, sc in window_scores(nx, p, y, ux, tests).items():
            rows.append(
                {"building": stem_id(d["path"]), "variant": name, "window": win,
                 **{f"rmse_{h}": v for h, v in sc.items()}, **info,
                 "seconds": time.time() - t0}
            )  # fmt: skip
    ref = d["test"]
    rows[0]["check_rmse_96"] = ref["rmse_96"]  # stored test score of the tree
    return {"rows": rows}


# %% R3 features (origin t, room i, horizon h; target time tau = t + h)
SETS = {
    "bias": [],
    "time": ["time"],
    "time+wea": ["time", "wea"],
    "time+wea+rhTset": ["time", "wea", "rhT"],
    "all_real": ["time", "wea", "rhT", "innov"],
    "innov_only": ["innov"],
    "time+ihs": ["time", "oracle"],
    "all_real+ihs": ["time", "wea", "rhT", "innov", "oracle"],
}
MLP_SETS = ["time", "time+wea", "time+wea+rhTset", "all_real", "all_real+ihs"]


def wmean(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Mean of x[lo:hi] (1-d x) for arrays of bounds."""
    cs = np.concatenate([[0.0], np.cumsum(x)])
    return (cs[hi] - cs[lo]) / (hi - lo)


def features(df: pd.DataFrame, rooms: list[str], u, E: dict, t: np.ndarray, h: int):
    """Feature blocks {name: (n_rooms * len(t), k)} and target, rows ordered room-major."""
    tau = t + h
    hod = (tau % 96) / 4.0
    dow = (tau // 96) % 7
    ta, ps = u[:, 0], u[:, 1]
    wind = df["wea_vWind"].ffill().fillna(0.0).to_numpy(float)
    ihs = internal_gains(df, rooms).to_numpy(float)
    e_all = np.nan_to_num(np.nanmean(E[1], axis=1))
    blocks, target, room_id = {k: [] for k in ("time", "wea", "rhT", "innov", "oracle")}, [], []
    for i, r in enumerate(rooms):
        tset = df[f"{r}_Tset"].ffill().fillna(20.0).to_numpy(float)
        rh = df[f"{r}_rh"].ffill().fillna(40.0).to_numpy(float)
        win = df[f"{r}_win"].fillna(0.0).to_numpy(float)
        ph = u[:, 2 + i]
        e1 = np.nan_to_num(E[1][:, i])
        blocks["time"].append(
            np.column_stack(
                [
                    np.sin(2 * np.pi * hod / 24),
                    np.cos(2 * np.pi * hod / 24),
                    np.sin(4 * np.pi * hod / 24),
                    np.cos(4 * np.pi * hod / 24),
                    np.sin(2 * np.pi * dow / 7),
                    np.cos(2 * np.pi * dow / 7),
                    np.isin(dow, (0, 6)),
                ]
            )
        )
        # no day-of-year features: 6 training weeks, a linear model extrapolates them
        blocks["wea"].append(np.column_stack([
            ta[tau], wmean(ta, t + 1, tau + 1), ta[t], ps[tau], wmean(ps, t + 1, tau + 1),
            wind[tau], ph[t], wmean(ph, t + 1, tau + 1)]))  # fmt: skip
        blocks["rhT"].append(np.column_stack(
            [rh[t], tset[tau], wmean(tset, t + 1, tau + 1), tset[t]]))  # fmt: skip
        blocks["innov"].append(np.column_stack([
            e1[t], wmean(e1, t - 3, t + 1), wmean(e1, t - 7, t + 1), wmean(e1, t - 15, t + 1),
            wmean(e_all, t - 3, t + 1), np.nan_to_num(E[h][t, i])]))  # fmt: skip
        blocks["oracle"].append(np.column_stack([
            ihs[tau, i], wmean(ihs[:, i], t + 1, tau + 1), wmean(ihs[:, i], tau - 15, tau + 1),
            win[tau], wmean(win, t + 1, tau + 1)]))  # fmt: skip
        target.append(E[h][tau, i])
        room_id.append(np.full(len(t), i))
    X = {k: np.vstack(v).astype(float) for k, v in blocks.items()}
    return X, np.concatenate(target), np.concatenate(room_id)


def stage3_data(tree_path: str, cache: str) -> None:
    """Feature matrices per horizon for the train+val and test origins, cached."""
    d = json.loads(Path(tree_path).read_text())
    df = load_building(d["path"])
    y, u, rooms = model_data(df)
    u = pd.DataFrame(u).ffill().fillna(0.0).to_numpy()
    z = np.load(Path(cache) / f"{stem_id(d['path'])}.npz")
    Etr = {h: z[f"Etr{h}"] for h in HORIZONS}
    Ete = {h: z[f"Ete{h}"] for h in HORIZONS}
    a, b = d["train"]
    c = d["val_end"]
    out = {}
    for h in H_ML:
        parts = {"tr": np.arange(a, c - h), "itr": np.arange(a, b - h), "iva": np.arange(b, c - h)}
        tw = [np.arange(s + W, e - h) for s, e in d["test_windows"].values()]
        parts["te"] = np.concatenate(tw)
        wid = np.concatenate([np.full(len(x), k) for k, x in enumerate(tw)])
        for name, t in parts.items():
            X, tgt, rid = features(df, rooms, u, Ete if name == "te" else Etr, t, h)
            for k, v in X.items():
                out[f"{h}_{name}_{k}"] = v
            out[f"{h}_{name}_y"], out[f"{h}_{name}_room"] = tgt, rid
            if name == "te":
                out[f"{h}_te_win"] = np.tile(wid, len(rooms))
    out["rooms"] = np.array([r.split("_", 2)[2] for r in rooms])
    np.savez(Path(cache) / f"{stem_id(d['path'])}_feat.npz", **out)


ROOM_NAMES = ("child1", "child2", "sleep", "bath", "living", "dining", "kitchen")


def design(z, h: int, part: str, blocks: list[str], by_name: bool) -> tuple[np.ndarray, ...]:
    """X with room one-hot (room index per building, or room name across buildings)."""
    rid = z[f"{h}_{part}_room"]
    if by_name:
        names = z["rooms"][rid]
        onehot = np.column_stack([names == n for n in ROOM_NAMES]).astype(float)
    else:
        onehot = np.eye(len(z["rooms"]))[rid]
    X = np.hstack([onehot, *(z[f"{h}_{part}_{k}"] for k in blocks)])
    yv = z[f"{h}_{part}_y"]
    ok = np.isfinite(yv) & np.isfinite(X).all(axis=1)
    return X[ok], yv[ok], rid[ok], ok


def ridge_fit(X, y, lam: float):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    ym = y.mean()
    w = np.linalg.solve(Z.T @ Z + lam * len(y) * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return lambda Xn: ((Xn - mu) / sd) @ w + ym


def mlp_fit(X, y, epochs: int, Xv=None, yv=None, seed: int = SEED):
    """Small MLP; with validation data returns (model, best epoch)."""
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    net = torch.nn.Sequential(
        torch.nn.Linear(X.shape[1], 64), torch.nn.SiLU(), torch.nn.Linear(64, 64),
        torch.nn.SiLU(), torch.nn.Linear(64, 1))  # fmt: skip
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)

    def predict(Xn):
        with torch.no_grad():
            Z = torch.tensor((Xn - mu) / sd, dtype=torch.float32)
            return net(Z)[:, 0].numpy().astype(float)

    best, best_ep = np.inf, epochs
    for ep in range(1, epochs + 1):
        for idx in torch.randperm(len(yt), generator=gen).split(1024):
            opt.zero_grad()
            loss = ((net(Xt[idx])[:, 0] - yt[idx]) ** 2).mean()
            loss.backward()
            opt.step()
        if Xv is not None:
            v = float(np.mean((predict(Xv) - yv) ** 2))
            if v < best:
                best, best_ep = v, ep
    return predict, best_ep


def room_rmse(err: np.ndarray, rid: np.ndarray) -> float:
    return float(np.mean([np.sqrt(np.mean(err[rid == r] ** 2)) for r in np.unique(rid)]))


def fit_eval(train, inner, test_z, h, blocks, model, by_name) -> tuple[float, float]:
    """Choose lambda / epochs on inner split, refit on train, RMSE before/after on test.
    train / inner: lists of feature npz (several for LOBO)."""

    def stack(zs, part, stride=1):
        xs = [design(z, h, part, blocks, by_name)[:2] for z in zs]
        return np.vstack([x[0][::stride] for x in xs]), np.concatenate([x[1][::stride] for x in xs])

    s = 2 if len(train) > 1 else 1
    Xi, yi = stack(inner, "itr", s)
    Xv, yv = stack(inner, "iva", s)
    Xtr, ytr = stack(train, "tr", s)
    Xte, yte, rid, _ = design(test_z, h, "te", blocks, by_name)
    if model == "ridge":
        lams = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
        val = [np.mean((ridge_fit(Xi, yi, lam)(Xv) - yv) ** 2) for lam in lams]
        pred = ridge_fit(Xtr, ytr, lams[int(np.argmin(val))])(Xte)
    else:
        _, ep = mlp_fit(Xi, yi, 40, Xv, yv)
        pred = mlp_fit(Xtr, ytr, ep)[0](Xte)
    return room_rmse(yte, rid), room_rmse(yte - pred, rid)


def stage3_fit(stem: str, all_stems: list[str], cache: str, mode: str) -> list[dict]:
    torch.set_num_threads(1)
    load = lambda s: dict(np.load(Path(cache) / f"{s}_feat.npz"))  # noqa: E731
    z = load(stem)
    others = [load(s) for s in all_stems if s != stem] if mode == "lobo" else [z]
    rows = []
    for h in H_ML:
        for set_name, blocks in SETS.items():
            for model in ("ridge", "mlp"):
                if model == "mlp" and set_name not in MLP_SETS:
                    continue
                if set_name == "bias" and mode == "lobo":
                    continue
                before, after = fit_eval(others, others, z, h, blocks, model, mode == "lobo")
                rows.append({"building": stem, "mode": mode, "model": model, "set": set_name,
                             "h": h, "before": before, "after": after})  # fmt: skip
    return rows


# %% R1 helpers
def spectrum(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalised periodogram (sums to 1) of a series with NaN -> 0, Hann window."""
    x = np.nan_to_num(x - np.nanmean(x))
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), d=DT)  # cycles per hour
    return f[1:], p[1:] / p[1:].sum()


def peak_stats(f, p, period: float) -> tuple[float, float]:
    """Peak-to-background ratio and variance fraction near 1/period (+-3 %)."""
    f0 = 1 / period
    near = np.abs(f / f0 - 1) < 0.03
    band = (np.abs(f / f0 - 1) < 0.3) & ~near
    return float(p[near].max() / np.median(p[band])), float(p[near].sum())


def season(doy: np.ndarray) -> np.ndarray:
    return np.select(
        [(doy < 59) | (doy >= 334), doy < 151, doy < 243], ["DJF", "MAM", "JJA"], "SON"
    )


def md(df: pd.DataFrame) -> str:
    def cell(v: object) -> str:
        return f"{v:.3g}" if isinstance(v, float) else str(v)

    head = ["", *map(str, df.columns)]
    rows = [[str(i), *map(cell, x)] for i, x in zip(df.index, df.to_numpy(), strict=True)]
    return "\n".join("| " + " | ".join(x) + " |" for x in [head, ["---"] * len(head), *rows])


def init_worker() -> None:
    torch.set_num_threads(1)


def pool_map(fn, args: list[tuple]) -> list:
    with mp.get_context("spawn").Pool(N_PROC, initializer=init_worker) as pool:
        return pool.starmap(fn, args)


# %% main
def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(sys.argv[1])
    out_dir = run / "analysis" / "residuals"
    cache = out_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    trees = select(run)
    meta = []
    for p in trees:
        d = json.loads(Path(p).read_text())
        meta.append({"building": stem_id(d["path"]), "tree": str(p), "path": d["path"],
                     "vent": int(re.search(r"vent(\d)", d["path"]).group(1)),
                     "roo": int(re.search(r"roo(\d)", d["path"]).group(1)),
                     "rooms": d["rooms"], "describe": d["describe"]})  # fmt: skip
    M = pd.DataFrame(meta).set_index("building")
    vent = M["vent"].to_dict()
    md_out = [f"# Residual analysis, run {run.name} (scripts/explore_10_residuals.py)\n",
              md(M[["vent", "roo", "describe"]])]  # fmt: skip

    def table(title: str, df: pd.DataFrame, note: str = "") -> None:
        md_out.append(f"\n## {title}\n\n{note + chr(10) * 2 if note else ''}{md(df)}\n")

    # stage 1: errors + oracle refits (heavy part, 6 workers)
    r2_csv = out_dir / "r2_oracle.csv"
    do_fits = not r2_csv.exists() or bool(os.environ.get("REDO1"))
    res = pool_map(stage1, [(str(p), str(cache), do_fits) for p in trees])
    if do_fits:
        pd.DataFrame([r for x in res for r in x["rows"]]).to_csv(r2_csv, index=False)
    R2 = pd.read_csv(r2_csv)

    # %% R1: residual structure over the whole series (3 years) with fixed params
    spec_rows, prof, corr_rows, seas_rows, specs = [], [], [], [], {0: {}, 1: {}}
    freqs = {}
    for bld, row in M.iterrows():
        df = load_building(row["path"])
        y, u, rooms = model_data(df)
        u = pd.DataFrame(u).ffill().fillna(0.0).to_numpy()
        z = np.load(cache / f"{bld}.npz")
        T = len(y)
        idx = np.arange(T)
        doy = df["day_of_the_year"].to_numpy()
        hod, dow = (idx % 96) // 4, (idx // 96) % 7
        wkend = np.isin(dow, (0, 6))
        heat_season = (doy >= 305) | (doy < 90)
        ihs = internal_gains(df, rooms).to_numpy(float)
        for h in (1, 96):
            for span, sl in SPANS.items():
                E = z[f"E{h}"][sl]
                hd, wk = hod[sl], wkend[sl]
                for i, r in enumerate(rooms):
                    e = E[:, i]
                    f, p = spectrum(e)
                    specs[row["vent"]].setdefault((h, span), []).append(p)
                    freqs[span] = f
                    st = {"building": bld, "vent": row["vent"], "room": r.split("_", 2)[2],
                          "h": h, "span": span}  # fmt: skip
                    for per in (168, 24, 12, 8):
                        st[f"peak_{per}h"], st[f"var_{per}h"] = peak_stats(f, p, per)
                    for lag in (4, 48, 96, 672):
                        a_, b_ = e[:-lag], e[lag:]
                        both = np.isfinite(a_) & np.isfinite(b_)
                        st[f"acf_{lag}"] = float(np.corrcoef(a_[both], b_[both])[0, 1])
                    g = pd.Series(e).groupby([hd, wk]).transform("mean").to_numpy()
                    st["diurnal_R2"] = float(np.nanvar(g) / np.nanvar(e))
                    fz = z[f"F{h}"][sl][:, i]
                    st["rmse_window_filter"] = float(np.sqrt(np.nanmean(e**2)))
                    st["rmse_one_pass"] = float(np.sqrt(np.nanmean(fz**2)))
                    spec_rows.append(st)
                    pf = pd.DataFrame({"span": span, "vent": row["vent"], "h": h,
                                       "hour": hd, "weekend": wk, "e": e})  # fmt: skip
                    keys = ["span", "vent", "h", "weekend", "hour"]
                    prof.append(pf.groupby(keys)["e"].agg(["sum", "count"]))
            E = z[f"E{h}"][W:]
            for i, r in enumerate(rooms):
                e = E[:, i]
                ok = np.isfinite(e)
                sea = season(doy[W:])
                for s_ in ("DJF", "MAM", "JJA", "SON"):
                    es = e[(sea == s_) & ok]
                    rm, bi = np.sqrt(np.mean(es**2)), es.mean()
                    seas_rows.append({"vent": row["vent"], "h": h, "season": s_,
                                      "rmse": rm, "bias": bi})  # fmt: skip
                feats = {
                    "ihs": ihs[:, i], "ihs_24h_mean": pd.Series(ihs[:, i]).rolling(96).mean(),
                    "win": df[f"{r}_win"].fillna(0), "rh": df[f"{r}_rh"].ffill(),
                    "Tset": df[f"{r}_Tset"].ffill(), "wind": df["wea_vWind"].ffill(),
                    "Ta": u[:, 0], "solar": u[:, 1], "heat": u[:, 2 + i],
                }  # fmt: skip
                for sname, mask in (("year", np.ones(T, bool)), ("heating", heat_season)):
                    c = {"building": bld, "vent": row["vent"], "h": h, "span": sname}
                    for k, v in feats.items():
                        v = np.asarray(v, float)[W:]
                        mk = mask[W:] & ok & np.isfinite(v)
                        c[k] = float(np.corrcoef(e[mk], v[mk])[0, 1]) if v[mk].std() > 0 else np.nan
                    corr_rows.append(c)
    S = pd.DataFrame(spec_rows)
    S.to_csv(out_dir / "r1_spectral.csv", index=False)
    cols = ["peak_168h", "peak_24h", "peak_12h", "peak_8h", "var_24h", "var_12h",
            "acf_4", "acf_48", "acf_96", "acf_672", "diurnal_R2"]  # fmt: skip
    table("R1 periodicity of the errors (median over rooms)",
          S.groupby(["span", "vent", "h"])[cols + ["rmse_window_filter", "rmse_one_pass"]]
          .median(),
          "h=1: one-step innovations, h=96: 24 h forecast errors. Filter restarted every 4 "
          "weeks (2-day warm-up, as in the test scoring); all = whole 3-year series, heat1 = "
          "first heating season (doy 304 .. 90). rmse_one_pass: same errors with one filter "
          "pass over the 3 years (no restarts). peak_P: periodogram peak / median of the "
          "neighbouring band (+-30 % in frequency); var_P: share of the error variance "
          "within +-3 % of 1/P; acf_L: "
          "autocorrelation at lag L steps; diurnal_R2: share of variance explained by the mean "
          "profile per (hour, weekend).")  # fmt: skip
    C = pd.DataFrame(corr_rows)
    C.to_csv(out_dir / "r1_correlations.csv", index=False)
    table("R1 correlation of the errors with candidate drivers (mean over rooms)",
          C.drop(columns="building").groupby(["span", "vent", "h"]).mean(),
          "Pearson correlation of e_h(t) with the driver at the target time t (ihs_24h_mean: "
          "mean over the preceding 24 h). heating: doy >= 305 or < 90.")  # fmt: skip
    table("R1 error by season (mean over rooms)",
          pd.DataFrame(seas_rows).groupby(["vent", "h", "season"])[["rmse", "bias"]]
          .mean().unstack("season"),
          "Models are fitted on 4 weeks from mid-November; summer is extrapolation.")  # fmt: skip

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, h in zip(axes, (1, 96), strict=True):
        for v in (0, 1):
            for span, ls in (("all", "-"), ("heat1", ":")):
                p = np.mean(specs[v][(h, span)], axis=0)
                p = np.convolve(p, np.ones(5) / 5, mode="same")
                ax.loglog(1 / freqs[span], p, label=f"vent {v}, {span}", lw=0.8, ls=ls,
                          color=f"C{v}")  # fmt: skip
        for per in (168, 24, 12, 8):
            ax.axvline(per, color="0.6", lw=0.5, ls=":")
        ax.set(xlim=(1, 2000), xlabel="period [h]", title=f"error spectrum, h = {LAB[h]}")
        ax.invert_xaxis()
    axes[0].set_ylabel("normalised power (mean over rooms)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "r1_spectrum.png", dpi=130)

    P = pd.concat(prof).groupby(level=[0, 1, 2, 3, 4]).sum()
    P = (P["sum"] / P["count"]).rename("mean").reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, h in zip(axes, (1, 96), strict=True):
        for (v, wk), g in P[(P["h"] == h) & (P["span"] == "heat1")].groupby(["vent", "weekend"]):
            ax.plot(g["hour"], g["mean"], label=f"vent {v}, {'weekend' if wk else 'weekday'}",
                    ls="--" if wk else "-", color=f"C{v}")  # fmt: skip
        ax.set(xlabel="hour of day (target time)", ylabel="mean error y - forecast [K]",
               title=f"h = {LAB[h]}, first heating season")  # fmt: skip
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "r1_hour_profile.png", dpi=130)
    table(
        "R1 mean error profile by hour (all rooms, mean) [K]",
        P.pivot_table(index="hour", columns=["span", "h", "vent", "weekend"], values="mean").iloc[
            ::3
        ],
    )

    # example: 24 h errors vs ihs over two winter weeks, one building per vent group
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    for ax, v in zip(axes, (0, 1), strict=True):
        bld = M.index[M["vent"] == v][0]
        row = M.loc[bld]
        df = load_building(row["path"])
        ihs = internal_gains(df, zones(df)).to_numpy()
        e = np.load(cache / f"{bld}.npz")["E96"]
        sl = slice(34176 + W, 34176 + W + 14 * 96)
        tt = np.arange(sl.start, sl.stop) / 96
        i = next(k for k, r in enumerate(row["rooms"]) if r.endswith("living"))
        ax.plot(tt, e[sl, i], lw=0.8, label="24 h error, living [K]")
        ax2 = ax.twinx()
        ax2.plot(tt, ihs[sl, i], lw=0.6, color="C3", alpha=0.6, label="ihs living [kW]")
        ax.set(title=f"{bld} (vent {v})", ylabel="K")
        ax2.set_ylabel("kW")
        ax.legend(loc="upper left", fontsize=7)
    axes[1].set_xlabel("day index")
    fig.tight_layout()
    fig.savefig(out_dir / "r1_example_week.png", dpi=130)

    # %% R2 oracle table
    R2["vent"] = R2["building"].map(vent)
    rc = [f"rmse_{h}" for h in HORIZONS]
    check = R2[(R2["variant"] == "orig") & (R2["window"] == "test")]
    table(
        "R2 sanity: recomputed test rmse_96 vs stored tree score",
        check.set_index("building")[["rmse_96", "check_rmse_96"]],
    )
    g = R2.groupby(["vent", "variant"])[rc].mean()
    g.columns = [LAB[h] for h in HORIZONS]
    table("R2 oracle refits: RMSE [K], mean over buildings and test windows (test, late, next)",
          g, "orig: run 09 params; refit: same fit settings re-run from orig (control); ihs: "
          "internal gains [kW] into each room air node with a fitted gain Gi per room; "
          "ihs_win: plus window term win*(Ta - mean room T) with conductance Gw per room. "
          "Same training window, init from the fitted params, kstep_w loss.")  # fmt: skip
    base = R2[R2["variant"] == "refit"].set_index(["building", "window"])[rc]
    ratio = []
    for var in ("ihs", "ihs_win"):
        x = R2[R2["variant"] == var].set_index(["building", "window"])[rc] / base
        x["variant"] = var
        ratio.append(x.reset_index())
    ratio = pd.concat(ratio)
    ratio["vent"] = ratio["building"].map(vent)
    g = ratio.groupby(["vent", "variant", "window"])[rc].median()
    g.columns = [LAB[h] for h in HORIZONS]
    table("R2 oracle / refit RMSE ratio (median over buildings)", g)
    extra = R2[R2["variant"].isin(["ihs", "ihs_win"]) & (R2["window"] == "test")]
    table("R2 fitted oracle gains (mean over rooms) and fit info",
          extra.set_index(["building", "variant"])[["Gi_mean", "Gw_mean", "converged", "n_iter",
                                                    "seconds"]])  # fmt: skip

    # %% R3 post-hoc correction
    r3_csv = out_dir / "r3_correction.csv"
    stems = list(M.index)
    if not r3_csv.exists() or os.environ.get("REDO3"):
        pool_map(stage3_data, [(str(p), str(cache)) for p in trees])
        args = [(s, stems, str(cache), mode) for mode in ("lobo", "building") for s in stems]
        rows = pool_map(stage3_fit, args)
        pd.DataFrame([r for x in rows for r in x]).to_csv(r3_csv, index=False)
    R3 = pd.read_csv(r3_csv)
    R3["vent"] = R3["building"].map(vent)
    R3["ratio"] = R3["after"] / R3["before"]
    before = R3.groupby(["vent", "h"])["before"].mean().unstack("h")
    table("R3 uncorrected test RMSE [K] (filter restarted per test window as in the "
          "scoring; mean over buildings)", before)  # fmt: skip
    order = list(SETS)
    for mode in ("building", "lobo"):
        g = R3[R3["mode"] == mode].pivot_table(index=["set", "model"], columns=["vent", "h"],
                                               values="ratio", aggfunc="mean")  # fmt: skip
        g = g.reindex([ix for s in order for ix in g.index if ix[0] == s])
        table(f"R3 RMSE after / before correction, {mode} (mean over buildings)", g,
              "per building: trained on the building's train+val windows (6 weeks); lobo: "
              "trained on the other 11 buildings' train+val windows (every 2nd origin). "
              "Features: time = hour (24/12 h harmonics), weekday, weekend at the target "
              "time (no day of year); wea = Ta, solar, wind (target, horizon mean, origin) "
              "and the "
              "room heating (origin, horizon mean); rhTset = rh at origin, Tset at target / "
              "horizon mean / origin; innov = last innovation, its 1/2/4 h means, house mean "
              "over 1 h and the last h-step error; ihs (oracle) = ihs at target, horizon "
              "mean, last-4 h mean, window at target and horizon mean.")  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, mode in zip(axes, ("building", "lobo"), strict=True):
        g = R3[(R3["mode"] == mode) & (R3["model"] == "ridge")]
        g = g.groupby(["set", "h"])["ratio"].mean().unstack("h").reindex(
            [s for s in order if s in set(g["set"])])  # fmt: skip
        g.plot.barh(ax=ax, width=0.8)
        ax.axvline(1, color="k", lw=0.5)
        ax.set(title=f"ridge, {mode}", xlabel="RMSE after / before")
    fig.tight_layout()
    fig.savefig(out_dir / "r3_ablation.png", dpi=130)

    (out_dir / "tables.md").write_text("\n".join(md_out))
    print("\n".join(md_out))


if __name__ == "__main__":
    main()
