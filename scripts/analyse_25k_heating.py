# %% [markdown]
# Heating share and outdoor temperature in the season windows of run 25k (notes/25k).
# Same 216 run-23 buildings and windows as analyse_25c_season12 (END / TEST). Per building and
# window: share of time steps with house heat input (sum of the room heat inputs) > 50 W,
# mean and std of Ta.
# Medians over buildings, by ventilation type too.
# Run: uv run --no-sync python scripts/analyse_25k_heating.py   (runs/<date>_25k_heating/)

# %%
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import analyse_25c_season12 as s12  # noqa: E402
from explore_12_yearfit import md  # noqa: E402

from rcfit.experiment import STEPS_DAY, building_data  # noqa: E402
from rcfit.runs import make_run_dir  # noqa: E402

WINDOWS = {f"train {w}": (lambda e, w=w: (e - 7 * w, e)) for w in (4, 12)} | {
    "test": lambda e: (e + 14 + 365, e + 14 + 365 + 28)
}


def building(tree: Path) -> list[dict]:
    d = json.loads(tree.read_text())
    _, u, _, _ = building_data(d["path"], "rooms")
    heat = u[:, 2:].sum(1)  # house heat input, kW
    rows = []
    for season, e in s12.END.items():
        for win, f in WINDOWS.items():
            a, b = (x * STEPS_DAY for x in f(e))
            rows.append({"building": Path(d["path"]).stem, "vent": d["vent"] if "vent" in d else
                         int(Path(d["path"]).stem.split("_vent")[1][0]), "season": season,
                         "window": win, "heat_on": float(np.mean(heat[a:b] > 0.05)),
                         "Ta": float(np.mean(u[a:b, 0])),
                         "Ta_sd": float(np.std(u[a:b, 0]))})  # fmt: skip
    return rows


def main() -> None:
    trees = s12.pick(0)
    with Pool(20) as p:
        rows = [r for rs in p.map(building, trees) for r in rs]
    T = pd.DataFrame(rows)
    run = make_run_dir({"name": "25k_heating", "n": len(trees), "threshold_W": 50})
    T.to_csv(run / "heating.csv", index=False)
    out = []
    for name, g in [("all", T), *((f"vent {v}", x) for v, x in T.groupby("vent"))]:
        t = g.groupby(["season", "window"])[["heat_on", "Ta", "Ta_sd"]].median().unstack()
        out.append(f"## {name} (median over buildings)\n\n" + md(t.loc[list(s12.END)].round(2)))
    (run / "tables.md").write_text("\n\n".join(out) + "\n")
    print("\n\n".join(out), "\n", run)


if __name__ == "__main__":
    main()
