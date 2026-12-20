# %% [markdown]
# Re-check of the error decomposition of the report section "Sources of the remaining error"
# (notes/25c_report_verify_inputs_seasons.md; origin: error_oracle in explore_22_absorb.py,
# runs/20261021_184047_22_absorb). No fitting: the plain refits ("base", run 12 structures,
# 4 training weeks, kstep_w; explore_12_augment.py cache) of the 24 aug24 buildings are
# forecast again on the test / late / next windows. Per room and horizon h, R^2 (OLS with
# constant, pooled over the three windows) of the h-step error at t on the means over the
# forecast horizon (t - h, t] of:
#   people (ihs, win * (Ta - T)), ihs, wflow           oracle signals, not model inputs
#   weather (Ta - T, Ps, wind)                         as in 22_absorb (T = measured room T)
#   weather_x (Ta, Ps, wind)                           without the measured T
#   Ps, Ta, wind, T (measured room T alone)
# Rooms averaged per building; medians over buildings. Also: the 22_absorb values for the
# same buildings (reproduction check).
# Run: uv run --no-sync python scripts/analyse_25c_error_shares.py [--windows test]
#      --windows test (or late, next, comma-separated): only these windows (owner's reporting
#      rule 2026-11-23: test window; notes/25g)
#      (writes runs/<date>_25c_error_shares/{shares.csv, tables.md})

# %%
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import explore_10_residuals as r10  # noqa: E402
import explore_12_augment as e12  # noqa: E402
import explore_22_absorb as a22  # noqa: E402
from explore_12_yearfit import md  # noqa: E402

from rcfit.models import network_from_dict  # noqa: E402
from rcfit.runs import load_config, make_run_dir  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ABSORB = ROOT / "runs" / "20261021_184047_22_absorb"
CACHE12 = ROOT / "runs" / "20261020_002844_12_final" / "analysis" / "augment" / "cache"
W = r10.W
HLAB = {1: "15 min", 4: "1 h", 24: "6 h", 96: "24 h"}
SETS = {
    "people": ["ihs", "wflow"],
    "ihs": ["ihs"],
    "wflow": ["wflow"],
    "weather": ["dT", "Ps", "wind"],
    "weather_x": ["Ta", "Ps", "wind"],
    "Ps": ["Ps"],
    "Ta": ["Ta"],
    "dT": ["dT"],
    "T": ["T"],
    "wind": ["wind"],
}


# %%
def shares(rec_path: Path, windows: tuple[str, ...]) -> list[dict]:
    rec = json.loads(rec_path.read_text())
    d = json.loads(Path(rec["tree"]).read_text())
    net = network_from_dict(d["network"])
    B = e12.building(rec["tree"], net)
    y, u, df = B["y"], B["u"], B["df"]
    tw = [tuple(v) for k, v in d["test_windows"].items() if k in windows]
    E = r10.errors_windows(net, rec["params"], y, u, tw)
    o = a22.oracle(B, 0, len(y))
    pad = lambda x: np.pad(x, ((W, 0), (0, 0)))  # noqa: E731
    m = y.shape[1]
    rep = lambda x: np.repeat(np.asarray(x, float)[:, None], m, 1)  # noqa: E731
    reg = {
        "ihs": pad(o["ihs"]),
        "wflow": pad(o["wflow"]),
        "dT": pad(o["dT"]),
        "Ps": rep(u[:, 1]),
        "Ta": rep(u[:, 0]),
        "T": y,
        "wind": rep(df["wea_vWind"].ffill().fillna(0.0).to_numpy()),
    }
    rows = []
    for h in r10.HORIZONS:
        mean = {}
        for k, v in reg.items():
            c = np.cumsum(np.nan_to_num(v), 0)
            mean[k] = (c - np.roll(c, h, 0)) / h  # mean over (t - h, t]
        row = {"building": e12.stem(rec["tree"]), "vent": rec["vent"], "h": h}
        for name, keys in SETS.items():
            r2 = [
                a22.ols_r2(E[h][:, i], np.column_stack([mean[k][:, i] for k in keys]))
                for i in range(m)
            ]
            row[name] = float(np.nanmean(r2))
        rows.append(row)
    return rows


# %%
def main() -> None:
    torch.set_num_threads(1)
    cfg = load_config(ABSORB / "config.yaml")
    want = a22.aug24_paths(cfg)
    recs = []
    for f in sorted(CACHE12.glob("*__base.json")):
        rec = json.loads(f.read_text())
        if Path(json.loads(Path(rec["tree"]).read_text())["path"]).name in want:
            recs.append(f)
    windows = ("test", "late", "next")
    if "--windows" in sys.argv:
        windows = tuple(sys.argv[sys.argv.index("--windows") + 1].split(","))
    name = f"25g_error_shares_{'_'.join(windows)}" if len(windows) < 3 else "25c_error_shares"
    run = make_run_dir({"name": name, "source": str(CACHE12), "n": len(recs), "windows": windows})
    S = pd.DataFrame([r for f in recs for r in shares(f, windows)])
    S.to_csv(run / "shares.csv", index=False)
    old = pd.read_csv(ABSORB / "analysis" / "errors.csv")
    old = old[old["variant"] == "base"]
    lines = [f"# Error shares of the plain refit ({len(recs)} buildings, aug24, {windows})\n"]
    for v, g in S.groupby("vent"):
        t = g.groupby("h")[list(SETS)].median().rename(index=HLAB)
        lines += [f"\n## vent {v}: median R^2 over buildings\n", md(t.round(3))]
    chk = old.groupby(["vent", "h"])[["r2_people", "r2_weather"]].median()
    new = S.groupby(["vent", "h"])[["people", "weather"]].median()
    lines += ["\n## Reproduction: 22_absorb (r2_*) vs this re-run\n", md(chk.join(new).round(3))]
    (run / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(run)


if __name__ == "__main__":
    main()
