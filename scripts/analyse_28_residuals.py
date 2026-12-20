# %% [markdown]
# Residual structure of the plain refits used in @res-aug (owner 2026-12-03, notes/25l): the 24
# aug24 buildings, run-12 structures refitted on their training weeks (same models as
# analyse_25c_error_shares.py / f15b), test window. Per room and horizon (15 min = innovations,
# 24 h): periodogram of the error (share of the variance at 24 h, 12 h, the 8 h / 6 h harmonics and
# at periods longer than a day), the share explained by a mean hour-of-day profile (R^2 of 24 hourly
# means), and the autocorrelation at a lag of one day. No fitting.
# Run: uv run --no-sync python scripts/analyse_28_residuals.py   (runs/<date>_28_residuals/)
# With `grid`: the same diagnostics for the augmented refits of the run-28 element grid (GRID,
# VARS; g_base = the plain refit), per variant (owner 2026-12-15: do the residuals get whiter?).
#   uv run --no-sync python scripts/analyse_28_residuals.py grid  (runs/<date>_28_residuals_aug/)

# %%
import json
import multiprocessing as mp
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import analyse_25c_error_shares as c25  # noqa: E402
import explore_10_residuals as r10  # noqa: E402
import explore_12_augment as e12  # noqa: E402
import explore_22_absorb as a22  # noqa: E402
import explore_22_ideas as e22i  # noqa: E402
from explore_12_yearfit import md  # noqa: E402

from rcfit.models import network_from_dict  # noqa: E402
from rcfit.runs import load_config, make_run_dir, safe_workers  # noqa: E402

H = {1: "15 min", 96: "24 h"}
PER_DAY = 96
LAGS = 3 * PER_DAY
CPD = np.linspace(0, 48, 961)  # common frequency grid for the cumulated periodogram
GRID = Path("runs/20261203_165756_28_aug_grid/cache")
VARS = ["g_base", "g_four", "g_cond", "g_rwosc", "g_four_cond", "g_rwosc_four_cond",
        "g_four_cond_pr"]  # fmt: skip


def acf(x: np.ndarray, lags: int) -> np.ndarray:
    x = x - x.mean()
    return np.array([1.0] + [np.corrcoef(x[:-k], x[k:])[0, 1] for k in range(1, lags + 1)])


def white_test(x: np.ndarray) -> dict:
    """Share of ACF lags (1..3 days) outside +-1.96/sqrt(n), and the largest distance of the
    cumulated periodogram from the white-noise line relative to the 95 % KS bound 1.36/sqrt(m)
    (> 1: not white)."""
    n = len(x)
    a = acf(x, LAGS)[1:]
    f, p = spectrum(x)
    cp = np.cumsum(p)
    m = len(cp) - 1
    d = np.abs(cp - f / f[-1]).max()
    return {"acf_out": float(np.mean(np.abs(a) > 1.96 / np.sqrt(n))),
            "cp_dmax_rel": float(d / (1.36 / np.sqrt(m)))}  # fmt: skip


def spectrum(e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Periodogram of one error series (NaN-free stretch), as a share of its variance;
    frequency in cycles per day."""
    e = e - e.mean()
    p = np.abs(np.fft.rfft(e)) ** 2
    f = np.fft.rfftfreq(len(e), d=1 / PER_DAY)
    p[0] = 0.0
    return f, p / p.sum()


def band(f: np.ndarray, p: np.ndarray, cpd: float) -> float:
    """Share within +-1 frequency bin of cpd cycles per day."""
    df = f[1] - f[0]
    return float(p[np.abs(f - cpd) <= 1.01 * df].sum())


def rows_of(rec_path: Path, grid: bool = False) -> tuple[list, list, list, list]:
    """Diagnostics of one refit. grid: a run-28 record, rebuilt with its variant's elements."""
    torch.set_num_threads(1)
    rec = json.loads(rec_path.read_text())
    d = json.loads(Path(rec["tree"]).read_text())
    net = network_from_dict(d["network"])
    var = rec.get("variant", "base")
    if grid:
        aug, dist = tuple(rec["network"]["augment"]), e22i.DISTURB.get(var, ())
        net = replace(net, augment=aug, disturb=dist)
        B = e22i.building(rec["tree"], net)
    else:
        B = e12.building(rec["tree"], net)
    y, u = B["y"], B["u"]
    s, e = d["test_windows"]["test"]
    E = r10.errors_windows(net, rec["params"], y, u, [(s, e)])
    hour = B["hour"]
    out, spec, white, cps = [], [], [], []
    for h, lab in H.items():
        for i in range(y.shape[1]):
            x = E[h][s:e, i]
            ok = np.isfinite(x)
            x, hr = x[ok], np.floor(hour[s:e][ok]).astype(int) % 24
            if len(x) < 4 * PER_DAY:
                continue
            f, p = spectrum(x)
            prof = pd.Series(x).groupby(hr).transform("mean").to_numpy()
            r2 = 1 - np.var(x - prof) / np.var(x)
            lag = PER_DAY
            ac = float(np.corrcoef(x[:-lag], x[lag:])[0, 1])
            out.append({"variant": var, "building": e12.stem(rec["tree"]),
                        "vent": rec["vent"], "room": i, "h": lab,
                        "rmse": float(np.sqrt(np.mean(x**2))),
                        "p24": band(f, p, 1), "p12": band(f, p, 2),
                        "p8_6": band(f, p, 3) + band(f, p, 4),
                        "slow": float(p[(f > 0) & (f < 0.9)].sum()),
                        "r2_hour": float(r2), "ac_1d": ac, "n": len(x),
                        **white_test(x)})  # fmt: skip
            key = {"variant": var, "vent": rec["vent"], "h": lab}
            white.append(pd.DataFrame({**key, "lag_h": np.arange(LAGS + 1) / 4,
                                       "acf": acf(x, LAGS)}))  # fmt: skip
            cps.append(pd.DataFrame({**key, "cpd": CPD, "cp": np.interp(CPD, f, np.cumsum(p))}))
            spec.append(pd.DataFrame({**key, "cpd": f, "p": p}))
    return out, spec, white, cps


def main(grid: bool = False) -> None:
    torch.set_num_threads(1)
    if grid:
        files = [f for v in VARS for f in sorted(GRID.glob(f"*__{v}.json"))]
    else:
        want = a22.aug24_paths(load_config(c25.ABSORB / "config.yaml"))
        tree = lambda f: json.loads(Path(json.loads(f.read_text())["tree"]).read_text())  # noqa: E731
        files = [f for f in sorted(c25.CACHE12.glob("*__base.json"))
                 if Path(tree(f)["path"]).name in want]  # fmt: skip
    with mp.get_context("spawn").Pool(safe_workers(24)) as pool:
        res = pool.starmap(rows_of, [(f, grid) for f in files])
    rows = [r for x in res for r in x[0]]
    specs, whites, cps = ([d for x in res for d in x[k]] for k in (1, 2, 3))
    by = ["variant", "h", "vent"]
    T = pd.DataFrame(rows)
    S = pd.concat(specs)
    S["cpd"] = S["cpd"].round(3)
    S = S.groupby([*by, "cpd"])["p"].median().reset_index()
    name = "28_residuals_aug" if grid else "28_residuals"
    run = make_run_dir({"name": name, "n_buildings": T["building"].nunique(),
                        "variants": VARS if grid else ["base"]})  # fmt: skip
    T.to_csv(run / "rooms.csv", index=False)
    S.to_csv(run / "spectrum.csv", index=False)
    qs = [0.25, 0.5, 0.75]
    A = pd.concat(whites).groupby([*by, "lag_h"])["acf"].quantile(qs)
    A = A.unstack().reset_index()
    A.to_csv(run / "acf.csv", index=False)
    C = pd.concat(cps).groupby([*by, "cpd"])["cp"].quantile(qs)
    C = C.unstack().reset_index()
    C.to_csv(run / "cp.csv", index=False)
    cols = ["rmse", "p24", "p12", "p8_6", "slow", "r2_hour", "ac_1d", "acf_out", "cp_dmax_rel"]
    out = T.groupby(by)[cols].median().round(3)
    out.insert(0, "rooms", T.groupby(by).size())
    if grid:  # sort by horizon, vent, then the order of VARS
        out = out.reset_index()
        out["k"] = out["variant"].map(VARS.index)
        out = out.sort_values(["h", "vent", "k"]).drop(columns="k").set_index(by)
    text = (
        "# Residual structure, aug24, test window\n\nMedian over rooms. rmse: of the error series "
        "used; p24 / p12 / "
        "p8_6: share of the error variance at 24 h / 12 h / 8 + 6 h (+-1 bin); slow: periods "
        "longer than ~27 h; r2_hour: variance explained by a mean hour-of-day profile; ac_1d: "
        "autocorrelation at one day; acf_out: share of lags 15 min - 3 days outside the 95 % "
        "white-noise band; cp_dmax_rel: largest distance of the cumulated periodogram from the "
        "white-noise line / 95 % KS bound (> 1: not white). vent 0 natural, 1 mechanical.\n\n"
        + md(out)
        + "\n"
    )
    (run / "tables.md").write_text(text)
    print(text, run)


if __name__ == "__main__":
    main(grid="grid" in sys.argv[1:])
