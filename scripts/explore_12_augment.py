# %% [markdown]
# Augmentation elements for unknown inputs (internal gains, ventilation / windows):
# in-model elements fitted with the model (rcfit.models disturb / augment) versus a
# post-hoc ridge correction of the k-step error (as R3 in explore_10_residuals.py).
# Structures: the final models of run 12 (trees/*fin_[abcd]*.json, done ones only),
# refitted with the settings of explore_11 (kstep_w, chunk 672, warmup 192, stride 8,
# max_iter 200, wide bounds), init from the tree params plus element defaults
# (rcfit.init.DISTURB_INIT), scored on the test windows test / late / next.
# Resume-safe: one JSON per building and variant in <out>/cache; rerun to continue or
# to rebuild the tables (`--report` skips the fits).
# Run: uv run python scripts/explore_12_augment.py runs/<date>_12_final [--report]
# Writes <run>/analysis/augment/{tables.md, results.csv, params.csv, elements.csv, *.png}.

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

import rcfit.runs

sys.path.insert(0, str(Path(__file__).parent))
import explore_10_residuals as r10  # noqa: E402  (scoring, errors, R3 features, ridge)

from rcfit.augment import apply_inputs, augment_inputs, conductance, hour_of_day  # noqa: E402
from rcfit.data import load_building, model_data  # noqa: E402
from rcfit.fit import WIDE_BOUNDS, fit_ml, loss_value  # noqa: E402
from rcfit.init import with_disturbance_defaults  # noqa: E402
from rcfit.kalman import kalman_filter, make_windows, to_tensors  # noqa: E402
from rcfit.models import FOURIER_PERIODS, OSC_PERIODS, discrete_system, network_from_dict  # noqa: E402,E501

N_MAX = 8  # processes (server: 512 threads per user, run 12 / year refits in parallel)
THREADS_START, THREADS_KILL = 450, 490  # start a job below, stop my newest job above
VARIANTS = {  # name: (disturb, augment); the first four run first on all buildings
    "base": ((), ()),
    "rw_osc": (("rw", "osc"), ()),
    "four": ((), ("four",)),
    "cond": ((), ("cond",)),
    "ou_osc": (("ou", "osc"), ()),
    "rh_tset": ((), ("rh", "tset")),
    "four_cond": ((), ("four", "cond")),
    "rw_osc_cond": (("rw", "osc"), ("cond",)),
}
POSTHOC = ("base", "best")  # ridge on top of base and of the best variant (val loss)
DT, W, HORIZONS, LAB = r10.DT, r10.W, r10.HORIZONS, r10.LAB
RC = [f"rmse_{h}" for h in HORIZONS]
EFFECT_KW = 0.05  # rms heat flow [kW] above which an element counts as used in a room


# %% data and refit (worker)
def building(tree_path: str, net) -> dict:
    """Tree, data and the inputs of `net` (u with augment columns)."""
    d = json.loads(Path(tree_path).read_text())
    df = load_building(d["path"])
    y, u, rooms = model_data(df)
    assert rooms == d["rooms"]
    u = pd.DataFrame(u).ffill().fillna(0.0).to_numpy()
    a, b = d["train"]
    hour = hour_of_day(df["day_of_the_year"].to_numpy(), DT)
    rh = df[[f"{r}_rh" for r in rooms]].to_numpy(float)
    tset = df[[f"{r}_Tset" for r in rooms]].to_numpy(float)
    ux = np.hstack([u, augment_inputs(net, y, hour, rh, tset, ref=slice(a, b))])
    return {"d": d, "df": df, "y": y, "u": ux, "rooms": rooms, "hour": hour}


def stem(tree_path: str) -> str:
    """Building id, e.g. Use0727_fin_a (Use ids repeat across the fin_* samples)."""
    d = json.loads(Path(tree_path).read_text())
    return f"{r10.stem_id(d['path'])}_{d['name']}"


def element_stats(net, p: dict, B: dict) -> list[dict]:
    """Per room: rms heat flow [kW] of every element on the training window (four: q(t);
    cond: H (Ta - T); rh/tset: |gain| (inputs have std 1 there); rw/ou: filtered state;
    osc: go * a), the cond conductance [W/K] and the rms heating power."""
    y, u, d = B["y"], B["u"], B["d"]
    a, b = d["train"]
    m = net.n_zones
    rows = [{"room": r.split("_", 2)[2], "zone": i, "heat_rms_kW":
             float(np.sqrt(np.mean(u[a:b, 2 + i] ** 2)))}
            for i, r in enumerate(B["rooms"])]  # fmt: skip
    hour = B["hour"][a:b]
    for i in net.zones_of("four"):
        z = net.node(i)
        w = [2 * np.pi * hour / P for P in FOURIER_PERIODS]
        q = sum(
            p[f"fa{P}_{z}"] * np.sin(x) + p[f"fb{P}_{z}"] * np.cos(x)
            for P, x in zip(FOURIER_PERIODS, w, strict=True)
        )
        rows[i]["four_kW"] = float(np.sqrt(np.mean(q**2)))
        rows[i]["four_amp24_kW"] = float(np.hypot(p[f"fa24_{z}"], p[f"fb24_{z}"]))
        rows[i]["four_peak_h"] = float(hour[np.argmax(q[:96])]) if len(q) >= 96 else np.nan
    if net.zones_of("cond"):
        H = conductance(net, p, hour)
        for c, i in enumerate(net.zones_of("cond")):
            flow = H[:, c] * (u[a:b, 0] - y[a:b, i])
            rows[i]["cond_kW"] = float(np.sqrt(np.nanmean(flow**2)))
            rows[i]["cond_H_mean_W_K"] = float(1000 * H[:, c].mean())
            rows[i]["cond_H_max_W_K"] = float(1000 * H[:, c].max())
    for kind, g in (("rh", "grh"), ("tset", "gts")):
        for i in net.zones_of(kind):
            rows[i][f"{kind}_kW"] = abs(p[f"{g}_{net.node(i)}"])
    if net.disturb:
        pt = {k: torch.tensor(v, dtype=torch.float64) for k, v in p.items()}
        with torch.no_grad():
            data = to_tensors(make_windows(y[a:b], u[a:b]), net.n_states, n_zero=net.n_disturb)
            data = apply_inputs(net, pt, data)
            xf = kalman_filter(*discrete_system(net, pt, DT), data, keep_states=True)[1]
        xf = xf[0, W:].numpy()
        k = net.n_nodes
        for kind in ("rw", "ou"):
            for i in net.zones_of(kind):
                rows[i][f"{kind}_kW"] = float(np.sqrt(np.mean(xf[:, k] ** 2)))
                k += 1
        if osc := net.zones_of("osc"):
            q = np.zeros((len(xf), m))
            for P in OSC_PERIODS:
                for i in osc:
                    q[:, i] += p[f"go_o{P}_{net.node(i)}"] * xf[:, k]
                k += 2
            for i in osc:
                rows[i]["osc_kW"] = float(np.sqrt(np.mean(q[:, i] ** 2)))
    return rows


def refit(tree_path: str, variant: str, out: str) -> None:
    disturb, augment = VARIANTS[variant]
    d = json.loads(Path(tree_path).read_text())
    net = replace(network_from_dict(d["network"]), disturb=disturb, augment=augment)
    B = building(tree_path, net)
    y, u = B["y"], B["u"]
    a, b = d["train"]
    c = d["val_end"]
    init = with_disturbance_defaults(net, d["params"])
    t0 = time.time()
    res = fit_ml(net, y[a:b], u[a:b], init, dt=DT, bounds=WIDE_BOUNDS, **r10.FIT)
    secs = time.time() - t0
    tests = {k: tuple(v) for k, v in d["test_windows"].items()}
    val = loss_value(net, res.params, y[b - W : c], u[b - W : c], DT, "kstep_w", W)
    rec = {"building": stem(tree_path), "variant": variant, "tree": tree_path,
           "vent": int(re.search(r"vent(\d)", d["path"]).group(1)), "seconds": secs,
           "n_iter": res.n_iter, "converged": res.converged, "at_bound": res.at_bound,
           "n_params": len(net.params), "n_states": net.n_states, "train_loss": res.loss,
           "val_loss": val, "params": res.params,
           "scores": r10.window_scores(net, res.params, y, u, tests),
           "elements": element_stats(net, res.params, B)}  # fmt: skip
    write_json(out, rec)


# %% post-hoc ridge correction (worker), as R3 of explore_10 with blocks time + innov
def posthoc(tree_path: str, variant: str, src: str, out: str) -> None:
    rec0 = json.loads(Path(src).read_text())
    disturb, augment = VARIANTS[rec0["variant"]]
    d = json.loads(Path(tree_path).read_text())
    net = replace(network_from_dict(d["network"]), disturb=disturb, augment=augment)
    B = building(tree_path, net)
    y, u, df, rooms = B["y"], B["u"], B["df"], B["rooms"]
    p = rec0["params"]
    a, b = d["train"]
    c = d["val_end"]
    tests = list(d["test_windows"].items())
    Etr = r10.errors_windows(net, p, y, u, [(a - W, c)])
    Ete = r10.errors_windows(net, p, y, u, [w for _, w in tests])
    blocks = ["time", "innov"]
    scores = {name: {} for name, _ in tests}
    for h in HORIZONS:
        z = {"rooms": np.array([r.split("_", 2)[2] for r in rooms])}
        parts = {"tr": np.arange(a, c - h), "itr": np.arange(a, b - h), "iva": np.arange(b, c - h)}
        tw = [np.arange(s + W, e - max(HORIZONS)) for _, (s, e) in tests]  # as window_scores
        parts["te"] = np.concatenate(tw)
        wid = np.tile(np.concatenate([np.full(len(x), k) for k, x in enumerate(tw)]), len(rooms))
        for part, t in parts.items():
            X, tgt, rid = r10.features(df, rooms, u, Ete if part == "te" else Etr, t, h)
            for k in blocks:
                z[f"{h}_{part}_{k}"] = X[k]
            z[f"{h}_{part}_y"], z[f"{h}_{part}_room"] = tgt, rid
        Xi, yi = r10.design(z, h, "itr", blocks, False)[:2]
        Xv, yv = r10.design(z, h, "iva", blocks, False)[:2]
        Xtr, ytr = r10.design(z, h, "tr", blocks, False)[:2]
        Xte, yte, rid, ok = r10.design(z, h, "te", blocks, False)
        lams = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
        err = [np.mean((r10.ridge_fit(Xi, yi, lam)(Xv) - yv) ** 2) for lam in lams]
        lam = lams[int(np.argmin(err))]
        res = yte - r10.ridge_fit(Xtr, ytr, lam)(Xte)
        for k, (name, _) in enumerate(tests):
            sel = wid[ok] == k
            scores[name][h] = r10.room_rmse(res[sel], rid[sel])
            scores[name][f"before_{h}"] = r10.room_rmse(yte[sel], rid[sel])
            scores[name][f"lam_{h}"] = lam
    write_json(out, {"building": rec0["building"], "variant": f"{variant}+ridge",
                     "on": rec0["variant"], "vent": rec0["vent"], "scores": scores})  # fmt: skip


def write_json(path: str, rec: dict) -> None:
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=float))
    tmp.rename(path)


def run_job(job: tuple) -> None:
    torch.set_num_threads(1)
    kind, *args = job
    try:
        refit(*args) if kind == "fit" else posthoc(*args)
    except Exception:
        write_json(args[-1], {"error": traceback.format_exc(), "job": list(job)})


# %% scheduler: one process per job, started only while the user's thread count is low
def user_threads() -> int:
    """User's thread count from /proc (no fork: ps can fail right at the thread limit)."""
    return rcfit.runs.user_threads() or 999


def finished_trees(run: Path) -> list[str]:
    out = []
    for p in sorted((run / "trees").glob("*fin_[abcd]*.json")):
        try:
            if json.loads(p.read_text()).get("done"):
                out.append(str(p))
        except json.JSONDecodeError:  # being written
            pass
    return out


def best_variant(cache: Path, bld: str) -> str | None:
    """In-model variant with the lowest validation kstep_w loss (None until all done)."""
    recs = [cache / f"{bld}__{v}.json" for v in VARIANTS]
    if not all(r.exists() for r in recs):
        return None
    vals = {}
    for r in recs:
        x = json.loads(r.read_text())
        if "error" not in x and np.isfinite(x["val_loss"]):
            vals[x["variant"]] = x["val_loss"]
    return min(vals, key=vals.get) if vals else None


def jobs_for(run: Path, cache: Path) -> list[tuple]:
    trees = finished_trees(run)
    ids = {t: stem(t) for t in trees}
    first, rest, post = [], [], []
    for i, v in enumerate(VARIANTS):
        for t in trees:
            out = cache / f"{ids[t]}__{v}.json"
            if not out.exists():
                (first if i < 4 else rest).append(("fit", t, v, str(out)))
    for t in trees:
        best = best_variant(cache, ids[t])
        if best is None:
            continue
        for v, on in zip(POSTHOC, ("base", best), strict=True):
            out = cache / f"{ids[t]}__{v}+ridge.json"
            if not out.exists():
                post.append(("post", t, v, str(cache / f"{ids[t]}__{on}.json"), str(out)))
    return first + rest + post


def schedule(run: Path, cache: Path) -> None:
    ctx = mp.get_context("spawn")
    running: list[tuple] = []  # (process, job)
    last_scan, pending = 0.0, []
    while True:
        for proc, job in [x for x in running if not x[0].is_alive()]:
            proc.join()
            running.remove((proc, job))
        if time.time() - last_scan > 60 or (not pending and not running):
            busy = {j[-1] for _, j in running}
            pending = [j for j in jobs_for(run, cache) if j[-1] not in busy]
            last_scan = time.time()
            print(f"{time.strftime('%H:%M')} pending {len(pending)}, running {len(running)}, "
                  f"threads {user_threads()}", flush=True)  # fmt: skip
            if not pending and not running:
                if len(finished_trees(run)) >= 72 or "--once" in sys.argv:
                    return
                time.sleep(120)  # wait for run 12 to finish more trees
                continue
        n = user_threads()
        if n > THREADS_KILL and running:
            proc, job = running.pop()
            proc.terminate()
            proc.join()
            pending.insert(0, job)
            print(f"threads {n}: stopped {job[2]} {Path(job[1]).name[:40]}", flush=True)
        elif pending and len(running) < N_MAX and n + 6 < THREADS_START:
            job = pending.pop(0)
            proc = ctx.Process(target=run_job, args=(job,))
            proc.start()
            running.append((proc, job))
            time.sleep(1)
        else:
            time.sleep(5)


# %% report
def load_results(cache: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list]:
    rows, prow, erow, errors = [], [], [], []
    for f in sorted(cache.glob("*.json")):
        x = json.loads(f.read_text())
        if "error" in x:
            errors.append((f.name, x["error"].strip().splitlines()[-1]))
            continue
        info = {k: x[k] for k in ("building", "variant", "vent")}
        extra = {k: x.get(k) for k in ("seconds", "n_iter", "converged", "n_params",
                                        "n_states", "val_loss", "on")}  # fmt: skip
        extra["n_at_bound"] = len(x.get("at_bound", []))
        for win, sc in x["scores"].items():
            rows.append({**info, **extra, "window": win,
                         **{f"rmse_{h}": sc[str(h)] for h in HORIZONS},
                         **{f"before_{h}": sc.get(f"before_{h}") for h in HORIZONS}})  # fmt: skip
        if "params" in x:
            prow.append({**info, **x["params"]})
            erow += [{**info, **e} for e in x["elements"]]
    return pd.DataFrame(rows), pd.DataFrame(prow), pd.DataFrame(erow), errors


def report(run: Path, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    R, P, E, errors = load_results(out_dir / "cache")
    R.to_csv(out_dir / "results.csv", index=False)
    P.to_csv(out_dir / "params.csv", index=False)
    E.to_csv(out_dir / "elements.csv", index=False)
    order = [*VARIANTS, *(f"{v}+ridge" for v in POSTHOC)]
    per_b = R.groupby(["vent", "variant", "building"])[RC].mean()  # mean over windows
    base = per_b.xs("base", level="variant")
    common = base.index  # buildings with a base fit
    med = per_b.groupby(["vent", "variant"]).median().rename(columns=lambda c: LAB[int(c[5:])])
    n_b = per_b.groupby(["vent", "variant"]).size().rename("n")
    med = med.join(n_b)
    rel = per_b.reset_index().merge(base.reset_index(), on=["vent", "building"],
                                    suffixes=("", "_b"))  # fmt: skip
    for c in RC:
        rel[c] = rel[c] / rel[c + "_b"]
    g = rel.groupby(["vent", "variant"])
    ratio = g[RC].median().rename(columns=lambda c: LAB[int(c[5:])])
    better = g[RC].agg(lambda s: float((s < 1).mean())).rename(columns=lambda c: LAB[int(c[5:])])

    def sort(df: pd.DataFrame) -> pd.DataFrame:
        key = df.index.get_level_values("variant").map(
            lambda v: order.index(v) if v in order else 99
        )
        return df.iloc[np.lexsort([key, df.index.get_level_values("vent")])]

    fits = R[~R["variant"].str.endswith("+ridge")].groupby(["building", "variant"]).first()
    fits = fits.reset_index()
    sb = fits[fits["variant"] == "base"].set_index("building")["seconds"]
    fits["sec_ratio"] = fits["seconds"] / fits["building"].map(sb)
    cost = fits.groupby("variant")[["seconds", "sec_ratio", "n_iter", "n_params",
                                    "n_states", "n_at_bound"]].median()  # fmt: skip
    cost["converged"] = fits.groupby("variant")["converged"].mean()
    cost["n"] = fits.groupby("variant").size()
    cost = cost.loc[[v for v in VARIANTS if v in cost.index]]
    post = R[R["variant"] == "best+ridge"].groupby("building")["on"].first()
    picks = post.value_counts().rename("n_buildings").to_frame()

    # per-room element usage: fraction of rooms with an rms heat flow above EFFECT_KW
    kinds = ["four", "cond", "rh", "tset", "rw", "ou", "osc"]
    use_rows = []
    for k in kinds:
        col = f"{k}_kW"
        if col not in E:
            continue
        sub = E[E[col].notna()]
        for v, gv in sub.groupby("variant"):
            use_rows.append({"element": k, "variant": v, "rooms": len(gv),
                             "used": float((gv[col] > EFFECT_KW).mean()),
                             "median_kW": float(gv[col].median()),
                             "p90_kW": float(gv[col].quantile(0.9)),
                             "median_heat_rms_kW": float(gv["heat_rms_kW"].median())})  # fmt: skip
    usage = pd.DataFrame(use_rows).set_index(["element", "variant"]) if use_rows else pd.DataFrame()
    E["vent"] = E["vent"].astype(int)
    by_room = {}
    for k in ("four", "cond", "osc", "rh", "tset"):
        col = f"{k}_kW"
        if col in E:
            single = {"four": "four", "cond": "cond", "osc": "rw_osc", "rh": "rh_tset",
                      "tset": "rh_tset"}[k]  # fmt: skip
            sub = E[(E["variant"] == single) & E[col].notna()]
            by_room[k] = sub.groupby(["vent", "room"])[col].agg(
                lambda s: float((s > EFFECT_KW).mean())
            )
    room_t = pd.DataFrame(by_room)
    if "cond_H_mean_W_K" in E:
        sub = E[E["variant"] == "cond"]
        room_t["cond_H_mean_W_K"] = sub.groupby(["vent", "room"])["cond_H_mean_W_K"].median()
        room_t["cond_H_max_W_K"] = sub.groupby(["vent", "room"])["cond_H_max_W_K"].median()
    if "four_amp24_kW" in E:
        sub = E[E["variant"] == "four"]
        room_t["four_amp24_kW"] = sub.groupby(["vent", "room"])["four_amp24_kW"].median()
        room_t["four_peak_h"] = sub.groupby(["vent", "room"])["four_peak_h"].median()
    room_t["n"] = E[E["variant"] == "base"].groupby(["vent", "room"]).size()

    md = [f"# Augmentation elements, run {run.name} (scripts/explore_12_augment.py)\n",
          f"{R['building'].nunique()} buildings ({len(common)} with base). Refits of the "
          "run-12 final structures (trees fin_a..d): kstep_w, chunk 672, warmup 192, stride "
          "8, max_iter 200, wide bounds, init = tree params + element defaults. In-model "
          "variants fit the elements with the model; post-hoc `*+ridge` = ridge correction "
          "of the h-step error from the latest innovations + time of day (R3 blocks time + "
          "innov, per building, lambda on train/val, refit on train+val) on top of base or "
          "of the in-model variant with the lowest validation loss (`best`). RMSE [K] per "
          "building = mean over the test windows (test, late, next) of the mean over rooms; "
          "15min = one-step forecasts. cond holds the room temperature of the forecast "
          f"origin. Element 'used' in a room: rms heat flow > {EFFECT_KW * 1000:.0f} W on "
          "the training window."]  # fmt: skip
    if errors:
        md.append(f"\n{len(errors)} failed jobs: " + "; ".join(f"{a}: {b}" for a, b in errors[:5]))

    def table(title: str, df: pd.DataFrame) -> None:
        md.append(f"\n## {title}\n\n{r10.md(df)}\n")

    table("Median RMSE [K] over buildings, by vent (0 natural, 1 mechanical)", sort(med))
    table("Median of RMSE / base RMSE (paired per building)", sort(ratio))
    table("Fraction of buildings improved over base (ratio < 1)", sort(better))
    table("Fit cost per in-model variant (medians; sec_ratio = seconds / base seconds)", cost)
    table("best+ridge: in-model variant picked by validation loss", picks)
    if len(usage):
        table("Element usage over rooms (rms heat flow on the training window)", usage)
    table(
        "Per room name and vent: fraction of rooms where the element is used (single-element "
        "variants; osc from rw_osc), cond conductance and four amplitude (medians)",
        room_t,
    )
    (out_dir / "tables.md").write_text("\n".join(md))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, v in zip(axes, (0, 1), strict=True):
        if v not in med.index.get_level_values(0):
            continue
        gm = med.loc[v].drop(columns="n")
        for var in [o for o in order if o in gm.index]:
            style = "s--" if var.endswith("+ridge") else "o-"
            ax.plot(list(gm.columns), gm.loc[var].to_numpy(), style, label=var)
        ax.set_title(f"vent {v}: median test RMSE over buildings")
        ax.set_xlabel("horizon")
        ax.set_ylabel("RMSE [K]")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "rmse_by_horizon.png", dpi=120)
    plt.close(fig)

    cols = [c for c in ("four", "cond", "osc", "rh", "tset") if c in room_t]
    if cols:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)
        for ax, v in zip(axes, (0, 1), strict=True):
            if v not in room_t.index.get_level_values(0):
                continue
            t = room_t.loc[v][cols]
            im = ax.imshow(t.to_numpy(float), vmin=0, vmax=1, cmap="viridis", aspect="auto")
            ax.set_xticks(range(len(cols)), cols)
            ax.set_yticks(range(len(t)), t.index)
            for (i, j), val in np.ndenumerate(t.to_numpy(float)):
                if np.isfinite(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="w", fontsize=8)
            ax.set_title(f"vent {v}: fraction of rooms using the element")
        fig.colorbar(im, ax=axes, shrink=0.8)
        fig.savefig(out_dir / "element_usage.png", dpi=120)
        plt.close(fig)
    print("\n".join(md))


def main() -> None:
    run = Path(sys.argv[1])
    out_dir = run / "analysis" / "augment"
    cache = out_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    if "--report" not in sys.argv:
        schedule(run, cache)
    report(run, out_dir)


if __name__ == "__main__":
    main()
