# %% [markdown]
# External data: NEST/UMAR (Di Natale et al. 2022, notes/14 Sec. 3, notes/15). Public
# preprocessed CSVs from gitlab.nccr-automation.ch/loris.dinatale/PCNN
# (saves/Data_preprocessed/UMAR__2018-06-01__2021-09-21__Data_{272,274}__15.csv), read as
# untrusted data with pandas only. One file per bedroom: T_out, Q_irr [W/m2], valve, own
# room temperature, T_1 (= living room 273, identical in both files), "Power room" [W]
# (disaggregated from the unit's total meter by valve time x design flow; cooling < 0),
# Case (+1 heating, -1 cooling season), time features. No power for the living room.
#
# Mapped onto rcfit: zones z0 = bedroom 274, z1 = bedroom 272, z2 = living 273 (heat 0:
# unknown), u = [Ta, Ps kW/m2, P274, P272, 0 kW]. Paper protocol (their code, base.py):
# NaN-free sequences per season (Case), warm start 12 steps, 12 h .. 3 days, stride 1 h;
# per season the last 20% of the sequences (chronological, non-overlapping cut) are the
# validation set; MAE at 1/6/12/24/48/72 h over those sequences, room 274.
# Our fit: run-12 protocol (4 training weeks, 2 validation weeks for the search, kstep_w,
# full start + short forward search) on one window per season just before the paper's
# validation part; each season's model is scored on that season's validation sequences.
# Run: python scripts/explore_13_nest.py [data_dir] [max_steps]
# Writes runs/<date>_13_nest/{config.yaml, sequences.csv, fits.json, scores.csv, tables.md}.

# %%
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rcfit.discover import SearchConfig, discover
from rcfit.evaluate import kstep_forecasts
from rcfit.experiment import STEPS_DAY
from rcfit.fit import fit_ml
from rcfit.init import signature_init
from rcfit.models import network_from_dict, parse_network
from rcfit.runs import make_run_dir

FILE = "UMAR__2018-06-01__2021-09-21__Data_{}__15.csv"
ROOMS = ("274", "272", "273")  # zone order; 273 = living room (T_1), no power
WARM, MIN_LEN, MAX_LEN, STRIDE = 12, 48, 288, 4  # paper App. D (steps of 15 min)
VAL_SHARE = 0.2
PAPER_H = {4: "1 h", 24: "6 h", 48: "12 h", 96: "24 h", 192: "48 h", 288: "72 h"}
PAPER = {"RC (paper)": [0.19, 0.58, 0.78, 0.93, 1.30, 1.48],
         "PCNN (paper)": [0.31, 0.55, 0.66, 0.77, 0.88, 0.88]}  # fmt: skip
CFG = {
    "name": "13_nest", "seed": 0, "dt": 0.25, "train_weeks": 4, "val_weeks": 2,
    "warmup_days": 2,
    "fit_kwargs": {"chunk": 672, "warmup": 192, "max_iter": 200, "bounds": "wide",
                   "kstep_stride": 8, "loss": "kstep_w"},
    "search": {"max_steps": 6, "alpha": 0.01, "min_rel_improve": 0.01, "val_horizon": 96,
               "init": "signature", "cold_start": "winner", "floor_moves": True,
               "exclude_moves": ["hidden"], "extra_hidden": 3, "phys_prune_R": 1000.0,
               "phys_prune_every": 3, "phys_prune_at": ["start"], "screen_iter": 20,
               "top_frac": 0.3, "top_k": 3, "criterion": "val_loss", "start": "full",
               "phases": ["forward"]},
    "candidate_max_iter": 100,
}  # fmt: skip


def md(df: pd.DataFrame, fmt: str = "{:.3g}") -> str:
    head = ["", *map(str, df.columns)]
    rows = [[str(i), *(fmt.format(v) if isinstance(v, float) else str(v) for v in x)]
            for i, x in zip(df.index, df.to_numpy(), strict=True)]  # fmt: skip
    return "\n".join("| " + " | ".join(x) + " |" for x in [head, ["---"] * len(head), *rows])


# %% loading
def load_umar(data_dir: Path) -> pd.DataFrame:
    """Both bedroom files on one 15-min index: T_out, Q_irr, T_<room>, P_<room> [W], valves,
    Case."""
    a = pd.read_csv(data_dir / FILE.format("274"), index_col=0, parse_dates=True)
    b = pd.read_csv(data_dir / FILE.format("272"), index_col=0, parse_dates=True)
    assert a.index.equals(b.index)
    return pd.DataFrame({
        "T_out": a["T_out"], "Q_irr": a["Q_irr"], "Case": a["Case"],
        "T_274": a["Room temperature"], "T_272": b["Room temperature"], "T_273": a["T_1"],
        "P_274": a["Power room"], "P_272": b["Power room"],
        "valve_274": a["valve"], "valve_272": b["valve"],
    })  # fmt: skip


def to_yu(df: pd.DataFrame, rooms: tuple[str, ...] = ROOMS) -> tuple[np.ndarray, np.ndarray]:
    """y (T, m) room temperatures, u (T, 2 + m) = [Ta, Ps kW/m2, P_room kW...] (0 where a
    room has no power signal). Rows with missing inputs get y = NaN (not used by the
    filter); the inputs there are forward-filled (power: 0)."""
    y = df[[f"T_{r}" for r in rooms]].to_numpy(float).copy()
    power = [df[f"P_{r}"] / 1000 if f"P_{r}" in df else pd.Series(0.0, df.index) for r in rooms]
    u = pd.concat([df["T_out"], df["Q_irr"] / 1000, *power], axis=1)
    y[u.isna().any(axis=1).to_numpy()] = np.nan
    u.iloc[:, :2] = u.iloc[:, :2].ffill().bfill()
    return y, u.fillna(0.0).to_numpy(float)


# %% paper protocol
def sequences(df: pd.DataFrame, room: str = "274") -> pd.DataFrame:
    """Prediction sequences as in the paper's code (models/base.py _create_sequences and
    train_test_validation_separation): per season, contiguous NaN-free stretches of the
    model's inputs and output, windows [b + STRIDE*x, min(b + WARM + MAX_LEN + STRIDE*x,
    end)] while the window keeps WARM + MIN_LEN steps; the last VAL_SHARE of each season's
    sequences (moved back so train and validation do not overlap) are validation."""
    cols = ["T_out", "Q_irr", f"valve_{room}", "T_273", f"T_{room}", f"P_{room}", "Case"]
    out = []
    for season, keep in (("heating", df["Case"] >= 0.5), ("cooling", df["Case"] <= 0.5)):
        ok = (df[cols].notna().all(axis=1) & keep).to_numpy()
        idx = np.flatnonzero(ok)
        jumps = np.concatenate([[True], np.diff(idx) != 1, [True]])
        begins, ends = idx[jumps[:-1]], idx[jumps[1:]]
        seqs = []
        for b, e in zip(begins, ends, strict=True):
            n = int(np.ceil((e - b - WARM - MIN_LEN) / STRIDE))
            seqs += [(b + STRIDE * x, min(b + WARM + MAX_LEN + STRIDE * x, e)) for x in range(n)]
        sep = int((1 - VAL_SHARE) * len(seqs))
        while sep > 1 and not seqs[sep - 1][1] < seqs[sep][0]:
            sep -= 1
        out += [{"season": season, "start": s, "end": e, "val": k >= sep}
                for k, (s, e) in enumerate(seqs)]  # fmt: skip
    seq = pd.DataFrame(out)
    seq["t_start"] = df.index[seq["start"]]
    return seq


def score_sequences(net, params, y, u, seq: pd.DataFrame, dt: float) -> pd.DataFrame:
    """Per validation sequence and paper horizon: absolute error of room 274 (zone 0) and
    squared error. The filter runs over all data before the forecast origin (the end of
    the 12-step warm start); the neighbour temperatures are forecast, not measured."""
    hz = list(PAPER_H)
    lo = int(seq["start"].min()) - 14 * STEPS_DAY
    hi = int(seq["end"].max()) + 1
    starts, fc = kstep_forecasts(net, params, y[lo:hi], u[lo:hi], dt, hz, warmup=0)
    pos = {s: k for k, s in enumerate(starts + lo)}
    rows = []
    for r in seq.itertuples():
        o = r.start + WARM - 1  # last warm-start step = filter state at the origin
        for h in hz:
            if o + h >= r.end or o not in pos:
                continue
            err = fc[h][pos[o], 0] - y[o + h, 0]
            rows.append({"season": r.season, "start": r.start, "h": h, "err": float(err)})
    return pd.DataFrame(rows)


# %% fits
def train_window(seq: pd.DataFrame, season: str, cfg: dict) -> tuple[int, int, int]:
    """Training [a, b) and search-validation [b, c) ending at the first validation sequence
    of the season, with 4 + 2 weeks."""
    c = int(seq[(seq["season"] == season) & seq["val"]]["start"].min())
    b = c - cfg["val_weeks"] * 7 * STEPS_DAY
    a = b - cfg["train_weeks"] * 7 * STEPS_DAY
    return a, b, c


def run_season(y, u, seq, season: str, cfg: dict, max_steps: int) -> dict:
    a, b, c = train_window(seq, season, cfg)
    w = cfg["warmup_days"] * STEPS_DAY
    search = {**cfg["search"], "max_steps": max_steps}
    for k in ("exclude_moves", "phys_prune_at", "phases"):
        search[k] = tuple(search[k])
    scfg = SearchConfig(dt=cfg["dt"], val_warmup=w, n_workers=1,
                        fit_kwargs=dict(cfg["fit_kwargs"], max_iter=cfg["candidate_max_iter"]),
                        **search)  # fmt: skip
    t0 = time.time()
    res = discover(y[a:b], u[a:b], y[b - w : c], u[b - w : c], scfg, log=print)
    return {"season": season, "train": (a, b), "val_end": c, "seconds": time.time() - t0,
            "network": res["network"], "describe": res["describe"], "params": res["params"],
            "start": {"network": res["start"]["network"], "params": res["start"]["params"]},
            "path": [s.get("accepted") for s in res["steps"]]}  # fmt: skip


def single_zone_fits(y, u, a: int, b: int, cfg: dict) -> dict:
    """Bedroom 274 alone (no neighbour, own power): Ti (2R1C-like without the neighbour
    resistance), TiTe and TiTh with nll and kstep_w."""
    nets = {"Ti": (["z0-amb"], None), "TiTe": (["z0-h0", "h0-amb"], None),
            "TiTh": (["z0-amb", "z0-h0"], {"z0": "h0"})}  # fmt: skip
    yy, uu = y[:, :1], u[:, :3]
    out = {}
    for name, (edges, heat) in nets.items():
        net = parse_network(1, edges, ["z0"], heat)
        init = signature_init(net, yy[a:b], uu[a:b], cfg["dt"])[0]
        for loss in ("nll", "kstep_w"):
            t0 = time.time()
            r = fit_ml(net, yy[a:b], uu[a:b], init, dt=cfg["dt"],
                       **dict(cfg["fit_kwargs"], loss=loss))  # fmt: skip
            out[f"{name} {loss}"] = (net, r.params, time.time() - t0)
    return out


# %%
if __name__ == "__main__":
    torch.set_num_threads(1)
    default = Path(os.environ["RCFIT_DATA"]).parent / "dataset_ext" / "nest_umar"
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    max_steps = int(sys.argv[2]) if len(sys.argv) > 2 else CFG["search"]["max_steps"]
    run = make_run_dir({**CFG, "data_dir": str(data_dir)})
    df = load_umar(data_dir)
    y, u = to_yu(df)
    seq = sequences(df)
    seq.to_csv(run / "sequences.csv", index=False)
    print(seq.groupby(["season", "val"]).agg(n=("start", "size"), first=("t_start", "min"),
                                              last=("t_start", "max")), flush=True)  # fmt: skip
    fits, errs = {}, []
    for season in ("heating", "cooling"):
        f = run_season(y, u, seq, season, CFG, max_steps)
        fits[season] = f
        a, b = f["train"]
        sz = single_zone_fits(y, u, a, b, CFG)
        full = seq["end"] - seq["start"] >= WARM + MAX_LEN  # the paper's ~2000 3-day sequences
        vs = seq[(seq["season"] == season) & seq["val"] & full]
        models = {"multi-zone search": (network_from_dict(f["network"]), f["params"], y, u),
                  "multi-zone start (full)": (network_from_dict(f["start"]["network"]),
                                              f["start"]["params"], y, u)}  # fmt: skip
        f["single_zone"] = {}
        for k, (net, p, sec) in sz.items():
            models[k] = (net, p, y[:, :1], u[:, :3])
            f["single_zone"][k] = {"network": asdict(net), "params": p, "seconds": sec}
        for name, (net, p, yy, uu) in models.items():
            e = score_sequences(net, p, yy, uu, vs, CFG["dt"])
            errs.append(e.assign(model=name))
        (run / "fits.json").write_text(json.dumps(fits, default=float))
        print(f"{season}: {f['describe']} ({f['seconds']:.0f} s)", flush=True)
    E = pd.concat(errs, ignore_index=True)
    E.to_csv(run / "scores.csv", index=False)
    E["abs"], E["sq"] = E["err"].abs(), E["err"] ** 2
    lines = [f"# NEST/UMAR, room 274 ({run.name})\n",
             "MAE / RMSE [K] on the paper's validation sequences (last 20% per season), "
             "per season model fitted on 4 weeks before them (run-12 protocol, "
             f"{max_steps} forward steps).\n"]  # fmt: skip
    for sname, g in [("pooled", E), *E.groupby("season")]:
        for stat in ("abs", "sq"):
            t = g.groupby(["model", "h"])[stat].mean().unstack("h")
            t = np.sqrt(t) if stat == "sq" else t
            t.columns = [PAPER_H[h] for h in t.columns]
            if sname == "pooled" and stat == "abs":
                t = pd.concat([t, pd.DataFrame(PAPER, index=list(PAPER_H.values())).T])
            n = g.groupby("h")["start"].nunique().to_dict()
            lines += [f"\n## {sname}, {'MAE' if stat == 'abs' else 'RMSE'} (sequences per "
                      f"horizon: {n})\n", md(t, "{:.2f}")]  # fmt: skip
    lines += ["\n## Fits\n"] + [
        f"- {s}: train {f['train']}, {f['describe']}, {f['seconds']:.0f} s search"
        for s, f in fits.items()
    ]
    (run / "tables.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {run}")
