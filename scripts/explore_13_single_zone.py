# %% [markdown]
# Single-zone baselines on the run-12 buildings (notes/14 Sec. 4, notes/15): the Bacher &
# Madsen (2011) model hierarchy on the house-mean temperature, fitted with nll and kstep_w on
# the same 4 training weeks as the trees, and Bacher-style forward selection (nll + LR test,
# alpha 0.05; kstep_w + the run-12 criterion: validation kstep_w loss, >= 1% gain).
# Scored on the trees' test/late/next windows against (a) the house mean and (b) every room
# (the single-zone forecast used for each room), next to the multi-zone final model
# (house mean = unweighted mean of its per-room forecasts, as in building_data).
# Resume-safe: one JSON per building in fits/.
# Run: python scripts/explore_13_single_zone.py runs/<date>_12_final 'fin_[abcd]' 3
# Writes <run>/analysis/single_zone/{fits/<tree>.json, scores.csv, models.csv, tables.md}.

# %%
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rcfit.data import parse_case
from rcfit.discover import lr_pvalue
from rcfit.evaluate import kstep_forecasts
from rcfit.experiment import STEPS_DAY, building_data
from rcfit.fit import fit_ml, loss_value
from rcfit.init import signature_init
from rcfit.models import Network, network_from_dict, parse_network
from rcfit.runs import load_config

# Bacher components, in Bacher's naming order (TiTmTeThTsAeRia)
ORDER = ("Tm", "Te", "Th", "Ts", "Ae", "Ria")
LADDER = ["Ti", "TiTe", "TiTh", "TiTm", "TiTs", "TiTeTh", "TiTmTe", "TiTeThTs",
          "TiTeThTsAe", "TiTeThTsAeRia", "TiTmTeThTsAeRia"]  # fmt: skip
LOSSES = ("nll", "kstep_w")
ALPHA = 0.05  # LR test (Bacher 2011)
MIN_REL = 0.01  # run-12 val_loss criterion
HZ = {1: "15 min", 4: "1 h", 24: "6 h", 96: "24 h"}


def md(df: pd.DataFrame, fmt: str = "{:.3g}") -> str:
    head = ["", *map(str, df.columns)]
    rows = [[str(i), *(fmt.format(v) if isinstance(v, float) else str(v) for v in x)]
            for i, x in zip(df.index, df.to_numpy(), strict=True)]  # fmt: skip
    return "\n".join("| " + " | ".join(x) + " |" for x in [head, ["---"] * len(head), *rows])


# %% Bacher models as rcfit networks
def comps_of(name: str) -> frozenset[str]:
    rest, out = name[2:], set()
    for c in sorted(ORDER, key=len, reverse=True):  # "Ria" before shorter tokens
        if c in rest:
            out.add(c)
            rest = rest.replace(c, "")
    assert not rest, name
    return frozenset(out)


def name_of(comps: frozenset[str]) -> str:
    return "Ti" + "".join(c for c in ORDER if c in comps)


def valid(comps: frozenset[str]) -> bool:
    return "Te" in comps or not comps & {"Ae", "Ria"}  # Ae, Ria only with an envelope


def bacher_network(comps: frozenset[str]) -> tuple[Network, dict[str, str]]:
    """Network and node -> role map ("i" air, "s" sensor, "e" envelope, "h" heater,
    "m" interior medium). Observed node z0 is the air (or the sensor with Ts). Ts: sensor
    node only coupled to the air. Te: Ti-Te-Ta (plus a direct Ti-Ta with Ria). Th: heating
    enters a heater node coupled to the air. Tm: medium coupled only to the air. Solar on
    the air (Aw), with Ae also on the envelope."""
    roles, hidden = {}, iter(f"h{k}" for k in range(5))
    if "Ts" in comps:
        air = next(hidden)
        roles.update(z0="s", **{air: "i"})
        edges = [f"z0-{air}"]
    else:
        air, edges = "z0", []
        roles["z0"] = "i"
    solar, heat = [air], {}
    if "Te" in comps:
        te = next(hidden)
        roles[te] = "e"
        edges += [f"{air}-{te}", f"{te}-amb"] + ([f"{air}-amb"] if "Ria" in comps else [])
        solar += [te] if "Ae" in comps else []
    else:
        edges.append(f"{air}-amb")
    if "Th" in comps:
        th = next(hidden)
        roles[th] = "h"
        edges.append(f"{air}-{th}")
        heat = {"z0": th}
    elif air != "z0":
        heat = {"z0": air}
    if "Tm" in comps:
        tm = next(hidden)
        roles[tm] = "m"
        edges.append(f"{air}-{tm}")
    return parse_network(1, edges, solar, heat), roles


def role_key(net: Network, roles: dict[str, str], key: str) -> str:
    """Parameter name with node names replaced by roles (R keys sorted), e.g. R_e-i."""
    kind, *nodes = key.split("_")
    if kind == "e":
        return "e_obs"
    rs = [roles.get(n, n) for n in nodes]
    return f"{kind}_{'-'.join(sorted(rs) if kind == 'R' else rs)}"


# %% one building
def fit_model(comps, cache, loss, data, cfg) -> dict:
    """Fit (cached) one Bacher model with one loss: from the signature start and warm from
    the best already fitted parent (one component less); keep the lower training loss."""
    key = (name_of(comps), loss)
    if key in cache:
        return cache[key]
    y_tr, u_tr, y_val, u_val, w = data
    net, roles = bacher_network(comps)
    sig = signature_init(net, y_tr, u_tr, cfg["dt"])[0]
    if "Ts" in comps:  # the sensor is a small capacity, not the air's share of the mass
        air = next(k for k, r in roles.items() if r == "i")
        sig["C_z0"] = 0.01 * sig[f"C_{air}"]
    starts = {"sig": sig}
    parents = [cache[(name_of(comps - {c}), loss)] for c in comps
               if (name_of(comps - {c}), loss) in cache]  # fmt: skip
    if parents:
        par = min(parents, key=lambda r: r["train_loss"])
        pnet, proles = bacher_network(comps_of(par["model"]))
        by_role = {role_key(pnet, proles, k): v for k, v in par["params"].items()}
        starts["warm"] = {k: by_role.get(role_key(net, roles, k), sig[k]) for k in net.params}
    kw = dict(cfg["fit_kwargs"], loss=loss)
    t0, fits = time.time(), {}
    for s, init in starts.items():
        fits[s] = fit_ml(net, y_tr, u_tr, init, dt=cfg["dt"], **kw)
    best = min(fits, key=lambda s: fits[s].loss if np.isfinite(fits[s].loss) else np.inf)
    res = fits[best]
    out = {"model": key[0], "loss": loss, "params": res.params, "nll": res.nll,
           "train_loss": res.loss, "n_params": res.n_params, "n_states": net.n_states,
           "converged": res.converged, "best_start": best, "seconds": time.time() - t0,
           "n_iter": res.n_iter, "describe": net.describe()}  # fmt: skip
    try:
        out["val_loss"] = loss_value(net, res.params, y_val, u_val, cfg["dt"], loss, w)
        out["val_kstep_w"] = loss_value(net, res.params, y_val, u_val, cfg["dt"], "kstep_w", w)
    except Exception:  # noqa: BLE001 - unstable fit: never selected
        out["val_loss"] = out["val_kstep_w"] = np.inf
    if not np.isfinite(out["val_loss"]):
        out["val_loss"] = np.inf
    cache[key] = out
    return out


def forward(loss: str, cache: dict, data, cfg) -> list[dict]:
    """Bacher forward selection from Ti. nll: add the extension with the lowest NLL if the
    LR test gives p < ALPHA. kstep_w: add the one with the lowest validation loss if it
    improves by more than MIN_REL."""
    cur = fit_model(frozenset(), cache, loss, data, cfg)
    path = [{"model": cur["model"], "p_value": None}]
    while True:
        comps = comps_of(cur["model"])
        cands = [comps | {c} for c in ORDER if c not in comps and valid(comps | {c})]
        if not cands:
            break
        res = [fit_model(c, cache, loss, data, cfg) for c in cands]
        if loss == "nll":
            best = min(res, key=lambda r: r["nll"])
            p = lr_pvalue(cur["nll"], best["nll"], best["n_params"] - cur["n_params"])
            accept = p < ALPHA
        else:
            best = min(res, key=lambda r: r["val_loss"])
            p = None
            accept = cur["val_loss"] - best["val_loss"] > MIN_REL * abs(cur["val_loss"])
        path.append({"model": best["model"], "p_value": p, "accepted": bool(accept)})
        if not accept:
            break
        cur = best
    return path


def errors(fc_house, starts, y_house, y_rooms, horizons) -> dict:
    """RMSE per horizon vs the house mean, and vs every room (mean over rooms).
    Single-zone forecasts are used for the rooms in two ways: room = the house forecast
    as is; delta = each room's last measurement plus the forecast house-mean change."""
    out = {}
    for h in horizons:
        f = fc_house[h]  # (n, 1) or (n, m) for a per-room forecast
        e_h = f.mean(axis=1) - y_house[starts + h, 0]
        out[f"house_{h}"] = float(np.sqrt(np.nanmean(e_h**2)))
        e_r = f - y_rooms[starts + h]  # (n, 1) broadcasts over the rooms
        out[f"room_{h}"] = float(np.mean(np.sqrt(np.nanmean(e_r**2, axis=0))))
        if f.shape[1] == 1:
            e_d = y_rooms[starts] + (f - y_house[starts]) - y_rooms[starts + h]
            out[f"delta_{h}"] = float(np.mean(np.sqrt(np.nanmean(e_d**2, axis=0))))
        else:
            out[f"delta_{h}"] = out[f"room_{h}"]
    return out


def all_scores(d: dict, models: list[dict], cfg: dict) -> list[dict]:
    """Scores of every single-zone model and of the tree's multi-zone model on the
    tree's test windows."""
    yh, uh, _, _ = building_data(d["path"], "house")
    yr, ur, _, _ = building_data(d["path"], "rooms")
    w = cfg["B"]["split"]["warmup_days"] * STEPS_DAY
    dt, hz = cfg["dt"], cfg["horizons"]
    scores = []
    for tname, (s, e) in d["test_windows"].items():
        for r in models:
            net, _ = bacher_network(comps_of(r["model"]))
            try:
                st, fc = kstep_forecasts(net, r["params"], yh[s:e], uh[s:e], dt, hz, w)
                sc = errors(fc, st, yh[s:e], yr[s:e], hz)
            except Exception:  # noqa: BLE001 - unstable model
                sc = {}
            scores.append({"window": tname, "model": r["model"], "loss": r["loss"], **sc})
        mz = network_from_dict(d["network"])
        st, fc = kstep_forecasts(mz, d["params"], yr[s:e], ur[s:e], dt, hz, w)
        scores.append({"window": tname, "model": "multi-zone", "loss": d["loss"],
                       **errors(fc, st, yh[s:e], yr[s:e], hz)})  # fmt: skip
    return scores


def run_building(tree_path: str, cfg: dict, out_path: str) -> dict:
    torch.set_num_threads(1)
    d = json.loads(Path(tree_path).read_text())
    yh, uh, _, _ = building_data(d["path"], "house")
    yr = building_data(d["path"], "rooms")[0]
    w = cfg["B"]["split"]["warmup_days"] * STEPS_DAY
    a, b = d["train"]
    c = d["val_end"]
    data = (yh[a:b], uh[a:b], yh[b - w : c], uh[b - w : c], w)
    cache: dict = {}
    t0 = time.time()
    for name in LADDER:
        for loss in LOSSES:
            fit_model(comps_of(name), cache, loss, data, cfg)
    paths = {loss: forward(loss, cache, data, cfg) for loss in LOSSES}
    sel = {"lr": next(p["model"] for p in reversed(paths["nll"]) if p.get("accepted", True)),
           "val": next(p["model"] for p in reversed(paths["kstep_w"])
                       if p.get("accepted", True))}  # fmt: skip
    fit_seconds = time.time() - t0
    scores = all_scores(d, list(cache.values()), cfg)
    out = {"tree": Path(tree_path).stem, "group": d["name"], "path": d["path"],
           **parse_case(d["path"]), "n_rooms": yr.shape[1],
           "models": [{k: v for k, v in r.items()} for r in cache.values()],
           "paths": paths, "selected": sel, "scores": scores, "fit_seconds": fit_seconds,
           "mz": {"n_params": len(network_from_dict(d["network"]).params),
                  "describe": d["describe"], "final_fit_seconds": d["seconds"],
                  "tree_seconds": d["seconds_total"]}}  # fmt: skip
    tmp = Path(out_path).with_suffix(".tmp")
    tmp.write_text(json.dumps(out, default=float))
    tmp.rename(out_path)
    return out


def run_safe(args: tuple) -> tuple[str, float | None, str]:
    try:
        r = run_building(*args)
        return r["tree"], r["fit_seconds"], ""
    except Exception:
        return Path(args[0]).stem, None, traceback.format_exc(limit=4)


# %% aggregation
def report(run: Path, out: Path, cfg: dict) -> None:
    res = []
    for p in sorted((out / "fits").glob("*.json")):
        r = json.loads(p.read_text())
        if "delta_96" not in r["scores"][-1]:  # fitted before the delta metric existed
            tree = json.loads((run / "trees" / f"{r['tree']}.json").read_text())
            r["scores"] = all_scores(tree, r["models"], cfg)
            p.write_text(json.dumps(r, default=float))
        res.append(r)
    if not res:
        print("no fits yet")
        return
    S = pd.DataFrame([{"tree": r["tree"], "vent": r["vent"], **s} for r in res
                      for s in r["scores"]])  # fmt: skip
    M = pd.DataFrame([{"tree": r["tree"], "vent": r["vent"], **{k: v for k, v in m.items()
                       if k != "params"}} for r in res for m in r["models"]])  # fmt: skip
    for r in res:  # label the selected models
        for crit, loss in (("lr", "nll"), ("val", "kstep_w")):
            sel = S[(S["tree"] == r["tree"]) & (S["model"] == r["selected"][crit])
                    & (S["loss"] == loss)].assign(model=f"sel_{crit}")  # fmt: skip
            S = pd.concat([S, sel], ignore_index=True)
    S["label"] = np.where(S["model"].str.startswith(("sel_", "multi")), S["model"],
                          S["model"] + " " + S["loss"])  # fmt: skip
    S.to_csv(out / "scores.csv", index=False)
    M.to_csv(out / "models.csv", index=False)
    n = S["tree"].nunique()
    keep = ["multi-zone", "sel_val", "sel_lr", "Ti kstep_w", "Ti nll", "TiTe kstep_w",
            "TiTh kstep_w", "TiTeTh kstep_w", "TiTh nll", "TiTeTh nll"]  # fmt: skip
    lines = [f"# Single-zone baselines vs multi-zone ({run.name}, {n} buildings)\n",
             "Median RMSE [K] over buildings. house = vs the house-mean temperature (multi-zone:"
             " mean of its room forecasts); room = mean over rooms of the per-room RMSE "
             "(single-zone: the house forecast used for every room); delta = per room, last "
             "measured room temperature + forecast change of the house mean. "
             "sel_lr = Bacher forward "
             "selection with nll + LR test (alpha 0.05); sel_val = kstep_w + validation "
             "kstep_w (>= 1%). Windows: test, late, next (pooled = mean over the windows "
             "per building).\n"]  # fmt: skip
    S["vent_g"] = "vent" + S["vent"].astype(str)
    for wname, g in [("test", S[S["window"] == "test"]), ("pooled", S)]:
        g = g.groupby(["tree", "vent_g", "label"]).mean(numeric_only=True).reset_index()
        for target in ("house", "room", "delta"):
            cols = [f"{target}_{h}" for h in HZ]
            for vg, gg in [("all", g), *g.groupby("vent_g")]:
                t = (
                    gg.groupby("label")[cols]
                    .median()
                    .reindex([k for k in keep if k in set(gg["label"])])
                )
                t.columns = list(HZ.values())
                lines += [f"\n## {wname}, {target}, {vg} (n={gg['tree'].nunique()})\n",
                          md(t, "{:.3f}")]  # fmt: skip
    # ratio single/multi per building
    g = S[S["window"] == "test"].pivot_table(index=["tree", "vent_g"], columns="label",
                                             values=[f"house_{h}" for h in HZ])  # fmt: skip
    rows = {}
    for lab in ("sel_val", "sel_lr", "Ti kstep_w"):
        rows[lab] = {f"{HZ[h]}": float((g[(f"house_{h}", lab)] / g[(f"house_{h}",
                     "multi-zone")]).median()) for h in HZ}  # fmt: skip
        rows[lab + " (n better than MZ, 24 h)"] = {
            "24 h": int((g[("house_96", lab)] < g[("house_96", "multi-zone")]).sum())
        }
    lines += [
        "\n## Single-zone / multi-zone, house-mean RMSE ratio on test (median per "
        "building; > 1: multi-zone better)\n",
        md(pd.DataFrame(rows).T, "{:.3g}"),
    ]
    sel = pd.DataFrame([{"vent": r["vent"], "lr": r["selected"]["lr"],
                         "val": r["selected"]["val"]} for r in res])  # fmt: skip
    for crit in ("lr", "val"):
        lines += [
            f"\n## Selected model ({crit}), count by vent\n",
            md(sel.groupby([crit, "vent"]).size().unstack(fill_value=0)),
        ]
    lines += [
        f"\n## Same pick by LR and val: {int((sel['lr'] == sel['val']).sum())} of {len(sel)}\n"
    ]
    pv = [p["p_value"] for r in res for p in r["paths"]["nll"][1:] if p["p_value"] is not None]
    lines += [f"LR steps: {len(pv)}, median p {np.median(pv):.2g}, share p < 0.05: "
              f"{np.mean(np.array(pv) < ALPHA):.2f}\n"]  # fmt: skip
    t = M.groupby(["model", "loss"])[["seconds", "n_iter", "n_params"]].median().unstack("loss")
    lines += ["\n## Fit cost per model (median s for both starts, L-BFGS iterations)\n",
              md(t.reindex([m for m in LADDER if m in t.index]
                           + sorted(set(t.index) - set(LADDER))), "{:.3g}")]  # fmt: skip
    cost = pd.DataFrame([{"single-zone all fits [s]": r["fit_seconds"],
                          "n single-zone fits": len(r["models"]),
                          "multi-zone final fit [s]": r["mz"]["final_fit_seconds"],
                          "multi-zone tree [s]": r["mz"]["tree_seconds"],
                          "multi-zone n_params": r["mz"]["n_params"]} for r in res])  # fmt: skip
    lines += ["\n## Cost per building (median)\n", md(cost.median().to_frame("median"))]
    (out / "tables.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({n} buildings)")


# %%
if __name__ == "__main__":
    run, group, n_workers = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    cfg = load_config(run / "config.yaml")
    out = run / "analysis" / "single_zone"
    (out / "fits").mkdir(parents=True, exist_ok=True)
    paths = [p for p in sorted((run / "trees").glob(f"B_{group}_*.json"))
             if json.loads(p.read_text()).get("done")]  # fmt: skip
    todo = [(str(p), cfg, str(out / "fits" / p.name)) for p in paths
            if not (out / "fits" / p.name).exists()][:limit]  # fmt: skip
    print(f"{len(paths)} finished trees, {len(todo)} to fit, {n_workers} workers", flush=True)
    t0 = time.time()
    if todo:
        with ProcessPoolExecutor(min(n_workers, len(todo)), get_context("spawn")) as pool:
            futs = [pool.submit(run_safe, a) for a in todo]
            for k, f in enumerate(as_completed(futs), 1):
                tree, sec, err = f.result()
                msg = f"{sec:.0f} s" if err == "" else f"ERROR\n{err}"
                print(f"{time.time() - t0:7.0f} s  {k}/{len(todo)}  {tree[:70]}  {msg}",
                      flush=True)  # fmt: skip
    report(run, out, cfg)
