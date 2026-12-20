# %% [markdown]
# Comparison on the three public example houses of Leprince et al. 2022 (owner 2026-12-14,
# notes/29): their method (Bacher ladder, one-step likelihood + LR test) vs the same ladder
# selected by validation kstep_w vs our structure search (run-12 protocol, single zone; plain
# and with q^d + G^d moves). Data `dataset_ext/leprince2022/blg_{1,2,3}.csv` (15 min, real
# Dutch homes, Nov 2021 - Jan 2022): yTi room temperature, Ta, Ps (solar), Thm (heat input
# proxy, scaled by 0.1 to kW-like values; a linear rescale changes no model).
# Split per house: last 14 days test, 7 days before validation, the rest training (blg_1 23
# days, blg_2/3 51 days); 2 days filter warm-up.
# Scores: test RMSE at 15 min / 1 h / 6 h / 24 h; one-step residual std on the training data
# (the sigma_e Leprince reports) and the cumulated-periodogram whiteness statistic.
# Run: uv run --no-sync python scripts/explore_29_leprince.py configs/29_leprince.yaml
#   (runs/<date>_29_leprince/{fits/*.json, scores.csv, tables.md})

# %%
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import explore_13_single_zone as e13  # noqa: E402
from explore_12_yearfit import md  # noqa: E402

from rcfit.discover import SearchConfig, discover, search_inputs, select_inputs  # noqa: E402
from rcfit.evaluate import kstep_forecasts  # noqa: E402
from rcfit.models import network_from_dict  # noqa: E402
from rcfit.runs import load_config, make_run_dir  # noqa: E402

PER_DAY = 96


def load_house(name: str) -> tuple[np.ndarray, np.ndarray, tuple, np.ndarray]:
    """y (T, 1), u with the base and q^d / G^d columns, their names, hour of day."""
    path = Path(os.environ["RCFIT_DATA"]).parent / "dataset_ext" / "leprince2022" / f"{name}.csv"
    df = pd.read_csv(path, sep=";", index_col=0, parse_dates=["t"])
    y = df[["yTi"]].to_numpy(float)
    u = np.column_stack([df["Ta"], df["Ps"], 0.1 * df["Thm"]]).astype(float)
    hour = (df["t"].dt.hour + df["t"].dt.minute / 60).to_numpy(float)
    ux, names = search_inputs(1, ("four", "cond"), y, u, hour)
    return y, ux, names, hour


def split(n: int, cfg: dict) -> tuple[int, int, int]:
    """End of training, end of validation (= start of test), warm-up steps."""
    c = n - cfg["test_days"] * PER_DAY
    b = c - cfg["val_days"] * PER_DAY
    return b, c, cfg["warmup_days"] * PER_DAY


def scores(net, p: dict, y, ux, names, b: int, c: int, w: int, hz: list[int]) -> dict:
    u = select_inputs(net, ux, names)
    out = {}
    st, fc = kstep_forecasts(net, p, y[c - w :], u[c - w :], 0.25, hz, w)
    for h in hz:
        e = fc[h][:, 0] - y[c - w :][st + h, 0]
        out[f"rmse_{h}"] = float(np.sqrt(np.nanmean(e**2)))
    st, fc = kstep_forecasts(net, p, y[:b], u[:b], 0.25, [1], w)  # training data, as Leprince
    e = fc[1][:, 0] - y[:b][st + 1, 0]
    e = e[np.isfinite(e)] - np.nanmean(e)
    out["sigma_train"] = float(e.std())
    pw = np.abs(np.fft.rfft(e))[1:] ** 2
    cp = np.cumsum(pw) / pw.sum()
    m = len(cp)
    out["cp_dmax_rel"] = float(np.abs(cp - np.arange(1, m + 1) / m).max() / (1.36 / np.sqrt(m)))
    return out


def job_ladder(house: str, cfg: dict, out: Path) -> None:
    y, ux, names, _ = load_house(house)
    b, c, w = split(len(y), cfg)
    u = select_inputs(e13.bacher_network(frozenset())[0], ux, names)
    data = (y[:b], u[:b], y[b - w : c], u[b - w : c], w)
    lcfg = {"dt": 0.25, "fit_kwargs": cfg["fit_kwargs"]}
    cache: dict = {}
    t0 = time.time()
    for name in e13.LADDER:
        for loss in e13.LOSSES:
            e13.fit_model(e13.comps_of(name), cache, loss, data, lcfg)
    paths = {loss: e13.forward(loss, cache, data, lcfg) for loss in e13.LOSSES}
    sel = {"lr": next(p["model"] for p in reversed(paths["nll"]) if p.get("accepted", True)),
           "val": next(p["model"] for p in reversed(paths["kstep_w"])
                       if p.get("accepted", True))}  # fmt: skip
    rows = []
    for r in cache.values():
        net = e13.bacher_network(e13.comps_of(r["model"]))[0]
        try:
            sc = scores(net, r["params"], y, ux, names, b, c, w, cfg["horizons"])
        except Exception:  # noqa: BLE001 - unstable model
            sc = {}
        rows.append({"model": r["model"], "loss": r["loss"], "n_params": r["n_params"],
                     "n_states": r["n_states"], **sc})  # fmt: skip
    write(out, {"house": house, "part": "ladder", "paths": paths, "selected": sel,
                "seconds": time.time() - t0, "rows": rows, "split": [b, c, w]})  # fmt: skip


def job_search(house: str, variant: str, cfg: dict, out: Path) -> None:
    y, ux, names, _ = load_house(house)
    b, c, w = split(len(y), cfg)
    s = dict(cfg["search"])
    for k in ("exclude_moves", "phys_prune_at"):
        s[k] = tuple(s[k])
    scfg = SearchConfig(dt=0.25, criterion="val_loss", val_warmup=w, start="full",
                        phases=("forward",), n_workers=1, inputs=names,
                        aug_moves=tuple(cfg["variants"][variant]),
                        fit_kwargs={**cfg["fit_kwargs"], "max_iter": cfg["candidate_max_iter"],
                                    "loss": "kstep_w"}, **s)  # fmt: skip
    t0 = time.time()
    log = open(out.with_suffix(".log"), "w")  # noqa: SIM115
    res = discover(y[:b], ux[:b], y[b - w : c], ux[b - w : c], scfg,
                   lambda m: print(m, file=log, flush=True))  # fmt: skip
    net = network_from_dict(res["network"])
    sc = scores(net, res["params"], y, ux, names, b, c, w, cfg["horizons"])
    write(out, {"house": house, "part": f"search_{variant}", "network": res["network"],
                "describe": net.describe(), "params": res["params"], "n_params": len(net.params),
                "n_states": net.n_states, "seconds": time.time() - t0, "scores": sc,
                "split": [b, c, w]})  # fmt: skip


def write(path: Path, rec: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=float))
    tmp.rename(path)


def run_job(job: tuple) -> str:
    torch.set_num_threads(1)
    try:
        if job[1] == "ladder":
            job_ladder(job[0], job[2], job[3])
        else:
            job_search(job[0], job[1], job[2], job[3])
        return f"{job[0]} {job[1]} done"
    except Exception:
        return f"{job[0]} {job[1]} FAILED\n{traceback.format_exc(limit=6)}"


def report(run: Path, cfg: dict) -> None:
    rows = []
    for f in sorted((run / "fits").glob("*.json")):
        d = json.loads(f.read_text())
        if d["part"] == "ladder":
            R = {(r["model"], r["loss"]): r for r in d["rows"]}
            sel = d["selected"]
            pick = {
                "Ti (nll)": ("Ti", "nll"),
                "ladder + LR test": (sel["lr"], "nll"),
                "ladder + validation kstep_w": (sel["val"], "kstep_w"),
            }
            for lab, key in pick.items():
                rows.append({"house": d["house"], "approach": lab, "model": key[0], **R[key]})
        else:
            rows.append({"house": d["house"], "approach": d["part"], "model": d["describe"],
                         "n_params": d["n_params"], "n_states": d["n_states"],
                         "seconds": d["seconds"], **d["scores"]})  # fmt: skip
    T = pd.DataFrame(rows)
    T.to_csv(run / "scores.csv", index=False)
    cols = ["house", "approach", "n_states", "n_params", *[f"rmse_{h}" for h in cfg["horizons"]],
            "sigma_train", "cp_dmax_rel"]  # fmt: skip
    text = ("# Leprince example houses, test window (last 14 days)\n\nRMSE [K] by horizon "
            "(steps of 15 min); sigma_train: one-step residual std on the training data; "
            "cp_dmax_rel: cumulated-periodogram distance / 95 % bound (> 1 not white).\n\n"
            + md(T[[c for c in cols if c in T]].set_index(["house", "approach"]).round(3))
            + "\n")  # fmt: skip
    (run / "tables.md").write_text(text)
    print(text)


def main() -> None:
    cfg = load_config(sys.argv[1])
    run = Path(sys.argv[2]) if len(sys.argv) > 2 else make_run_dir(cfg)
    fits = run / "fits"
    fits.mkdir(exist_ok=True)
    jobs = [(h, part, cfg, fits / f"{h}__{part}.json")
            for h in cfg["houses"] for part in ("ladder", *cfg["variants"])]  # fmt: skip
    todo = [j for j in jobs if not j[3].exists()]
    print(f"{run}: {len(todo)} of {len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(len(todo) or 1, mp_context=get_context("spawn")) as ex:
        for f in as_completed([ex.submit(run_job, j) for j in todo]):
            print(f.result(), flush=True)
    report(run, cfg)


if __name__ == "__main__":
    main()
