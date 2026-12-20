"""ThermBuild dataset (Raisch et al. 2026, arXiv 2606.01994): loading and model inputs.

Layout under $RCFIT_DATA (see notes/01_dataset.md):
  measure/*_imputed.csv, *_raw.csv, *_roomTemp.csv   2 real TwinHouses, 15 months
  sim/*.csv                                         TRNSYS buildings, 3 years
All at 15 min. Units: temperatures degC, powers kW (dist_thP, hp_*) or W (room ihs),
irradiance W/m2, valve 0..1.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOMS = ("child1", "child2", "sleep", "bath", "living", "dining", "kitchen")
DT = 0.25  # hours


def parse_case(path: str | Path) -> dict[str, str]:
    """Case parameters from a file name, e.g. age1_Use0002_setB1_masshea_size120_..."""
    stem = Path(path).stem
    out = {}
    for tok in stem.split("_"):
        m = re.fullmatch(r"(age|Use|setB|mass|size|SoProt|roo|BSE|vent|rot|wet)(\w+)", tok)
        if m:
            out[m.group(1)] = m.group(2)
        elif tok.isdigit() and "vent" in out and "acr" not in out:
            out["acr"] = tok  # average ventilation air flow [m3/h]
        elif tok in ("imputed", "raw", "roomTemp"):
            out["variant"] = tok
    return out


def load_building(path: str | Path) -> pd.DataFrame:
    """One building as a DataFrame indexed by time in hours since the first sample.

    Real files count TIME in samples, simulated files in hours; both become hours.
    """
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    t = df.pop("TIME").to_numpy(float)
    if np.allclose(np.diff(t), 1.0):
        t = t * DT
    df.index = pd.Index(t - t[0], name="hours")
    return df


def zones(df: pd.DataFrame) -> list[str]:
    """Rooms that exist in this building (Tair not all NaN), as 'room_<i>_<name>'."""
    out = []
    for i, name in enumerate(ROOMS, start=1):
        col = f"room_{i}_{name}"
        if f"{col}_Tair" in df and df[f"{col}_Tair"].notna().any():
            out.append(col)
    return out


def room_heat(df: pd.DataFrame, rooms: list[str]) -> pd.DataFrame:
    """Estimated underfloor heating power per room [kW] (cooling negative).

    The data has no per-room heat or flow, only the circuit total (dist_thP) and per room
    the valve signal and return temperature. The total is split in proportion to
    valve * |T_supply - T_return,room|; where that is zero for all rooms (e.g. return
    temperatures not logged), by valve only, else equally, so the total is always kept.
    No flow gate: in the real data dist_Vol reads 0 for the whole second heating season
    while the heat meter keeps recording (notes/01_dataset.md, "Bug 1").
    Unknown per-room flow factors are left to the model.
    """
    total = df["dist_thP"].fillna(0.0)
    t_sup = df["dist_Tflow_store_ufh"]
    valve = pd.DataFrame({r: df[f"{r}_valve"].clip(0, 1).fillna(0.0) for r in rooms})
    drop = pd.DataFrame({r: (t_sup - df[f"{r}_Tret"]).abs().fillna(0.0) for r in rooms})
    equal = pd.DataFrame(1.0, index=df.index, columns=rooms)
    shares = equal
    for cand in (valve, valve * drop):  # later = preferred, used where it is non-zero
        shares = cand.where(cand.sum(axis=1) > 0, shares, axis=0)
    return shares.div(shares.sum(axis=1), axis=0).mul(total, axis=0)


def internal_gains(df: pd.DataFrame, rooms: list[str]) -> pd.DataFrame:
    """Internal heat gains per room [kW] from the `ihs` columns (W).

    Merged rooms (kitchen in roo2; kitchen and dining in roo1) have no temperature but
    still carry their gains; they are added to the living room they were merged into.
    """
    gains = pd.DataFrame({r: df[f"{r}_ihs"].fillna(0.0) / 1000 for r in rooms})
    living = next(r for r in rooms if r.endswith("_living"))
    for i, name in enumerate(ROOMS, start=1):
        col = f"room_{i}_{name}"
        if col not in rooms and f"{col}_ihs" in df:
            gains[living] += df[f"{col}_ihs"].fillna(0.0) / 1000
    return gains


def model_data(df: pd.DataFrame, ihs: str = "none") -> tuple[np.ndarray, np.ndarray, list[str]]:
    """y (T, m) room air temperatures and u (T, 2 + m) = [Ta, Ps, Ph_room...] for rcfit.

    Ps: global horizontal irradiance (beam + diffuse) in kW/m2.
    Ph: estimated heating power per room (`room_heat`), kW.
    ihs: "none" (default: not measured in a real house) or "add" (internal gains added
    to Ph with factor 1). A separate input with its own fitted gain needs model support.
    """
    rooms = zones(df)
    y = df[[f"{r}_Tair" for r in rooms]].to_numpy(float)
    ps = (df["wea_IbeamHor"] + df["wea_IdiffHor"]).to_numpy(float) / 1000
    ph = room_heat(df, rooms)
    if ihs == "add":
        ph = ph + internal_gains(df, rooms)
    elif ihs != "none":
        raise ValueError(f"ihs must be 'none' or 'add', got {ihs!r}")
    u = np.column_stack([df["wea_Tair_out"].to_numpy(float), ps, ph.to_numpy(float)])
    return y, u, rooms
