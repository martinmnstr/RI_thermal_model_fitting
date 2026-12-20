"""Shared pieces of the experiment runners: building selection, data, splits, scoring."""

import json

import numpy as np
import pandas as pd

from rcfit.data import load_building, model_data, parse_case, zones
from rcfit.evaluate import kstep_forecasts, simulation_errors, time_constants
from rcfit.fit import loss_value
from rcfit.models import Network
from rcfit.runs import data_dir

STEPS_DAY = 96


def sim_cases() -> pd.DataFrame:
    """All simulated buildings with their case parameters (one row per file)."""
    sims = sorted((data_dir() / "sim").glob("*.csv"))
    return pd.DataFrame([{"path": str(p), **parse_case(p)} for p in sims])


def pick_per_cell(
    cases: pd.DataFrame, by: list[str], n: int, seed: int, exclude: set[str] = frozenset()
) -> list[str]:
    """n random buildings (seeded) per combination of the `by` case parameters."""
    rng = np.random.default_rng(seed)
    out = []
    for _, g in cases[~cases["path"].isin(exclude)].groupby(by):
        out += list(rng.choice(g["path"], min(n, len(g)), replace=False))
    return out


def real_buildings() -> list[str]:
    return [str(p) for p in sorted((data_dir() / "measure").glob("*_raw.csv"))]


def building_data(
    path: str, zones_kind: str
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """y, u and day of year per step, for the house (mean of rooms, total heat) or per room
    (valve split). Inputs Ta, global solar [kW/m2], heat [kW]; no internal gains."""
    df = load_building(path)
    if zones_kind == "house":
        rooms = zones(df)
        tair = df[[f"{r}_Tair" for r in rooms]]
        y = tair.mean(axis=1).where(tair.notna().all(axis=1)).to_numpy()[:, None]
        u = np.column_stack(
            [df["wea_Tair_out"], (df["wea_IbeamHor"] + df["wea_IdiffHor"]) / 1000, df["dist_thP"]]
        )
        names = ["house"]
    else:
        y, u, names = model_data(df)
    u = pd.DataFrame(u).ffill().fillna(0.0).to_numpy()  # rare weather/heat gaps
    return y, u, names, df["day_of_the_year"].to_numpy()


def first_index(doy: np.ndarray, day: int, after: int = 0) -> int:
    """First step at or after `after` whose day of year is `day`."""
    return after + int(np.flatnonzero(doy[after:] == day)[0])


def score(
    net: Network, params: dict, y: np.ndarray, u: np.ndarray, dt: float, horizons: list[int], w: int
) -> dict:
    """Forecast RMSE per horizon (mean over zones; per zone and spread at the longest),
    bias, pure-simulation RMSE, and the three fitting losses on the data after `w`."""
    starts, fc = kstep_forecasts(net, params, y, u, dt, horizons, warmup=w)
    out = {}
    for h, f in fc.items():
        err = f - y[starts + h]
        per_zone = np.sqrt(np.nanmean(err**2, axis=0))
        out[f"rmse_{h}"] = float(np.mean(per_zone))
        if h == max(horizons):
            out[f"rmse_{h}_zone_std"] = float(np.std(per_zone))
            out[f"rmse_{h}_per_zone"] = json.dumps([round(float(v), 4) for v in per_zone])
            out[f"bias_{h}"] = float(np.nanmean(err))
    sim = simulation_errors(net, params, y, u, dt, w)
    out["sim_rmse"] = float(np.mean(np.sqrt(np.nanmean(sim**2, axis=0))))
    for loss in ("nll", "kstep", "kstep_w"):
        out[f"loss_{loss}"] = loss_value(net, params, y, u, dt, loss, w)
    return out


def describe_fit(net: Network, params: dict) -> dict:
    """Time constants and, for one zone, the steady-state UA [W/K]."""
    import torch

    from rcfit.models import system

    taus = time_constants(net, params)
    out = {"tau_min_h": float(taus[0]), "tau_max_h": float(taus[-1])}
    if net.n_zones == 1:
        p = {k: torch.tensor(v, dtype=torch.float64) for k, v in params.items()}
        A, B, _ = (t.numpy() for t in system(net, p))
        x = -np.linalg.lstsq(A, B @ np.array([0.0, 0.0, 1.0]), rcond=None)[0]
        out["UA_W_K"] = 1000 / x[0] if np.isfinite(x[0]) and x[0] != 0 else float("nan")
    return out
