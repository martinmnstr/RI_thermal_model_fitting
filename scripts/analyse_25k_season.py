# %% [markdown]
# Season matrix, structure x refit length (notes/25k, owner 2026-12-02). Reads the scores of
# `analyse_25c_season12.py --n 0 --struct both` (216 run-23 buildings; 4w and 12w structures,
# each refitted on 4 and 12 weeks ending on the same day per season; test one year later, plus
# "run" = the runs' own test window, 22 Dec - 21 Jan, where it does not overlap training).
# Writes <run>/tables.md: 24 h levels per arm, paired ratios (length at fixed structure, structure
# at fixed length, matched 12w/12 weeks vs 4w/4 weeks), diagonal / off-diagonal summaries.
# Run: uv run --no-sync python scripts/analyse_25k_season.py [<run dir>]

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from explore_12_yearfit import md  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEASONS = ["winter", "spring", "summer", "autumn"]
COLS = [*SEASONS, "run"]
ARMS = ["4w/4w", "4w/12w", "12w/4w", "12w/12w", "4w/year", "12w/year"]  # structure / refit length
RATIOS = {"length, 4w structure": ("4w/12w", "4w/4w"),
          "length, 12w structure": ("12w/12w", "12w/4w"),
          "structure, 4-week refit": ("12w/4w", "4w/4w"),
          "structure, 12-week refit": ("12w/12w", "4w/12w"),
          "matched: 12w on 12 weeks vs 4w on 4 weeks": ("12w/12w", "4w/4w")}  # fmt: skip


def summary(r: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Same season / other seasons / run window: median ratio, bootstrap CI, share improved."""
    out = {}
    parts = {"same season": r[r["train"] == r["test"]],
             "other seasons": r[(r["train"] != r["test"]) & (r["test"] != "run")],
             "run test window": r[r["test"] == "run"]}  # fmt: skip
    for k, x in parts.items():
        v = x["r"].dropna().to_numpy()
        b = np.median(rng.choice(v, (2000, len(v))), axis=1)
        out[k] = f"{np.median(v):.3f} [{np.quantile(b, 0.025):.3f}, {np.quantile(b, 0.975):.3f}] " \
                 f"{(v < 1).mean():.0%}"  # fmt: skip
    return out


def main() -> None:
    run = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else sorted(ROOT.glob("runs/*_25k_season_struct"))[-1]
    )
    S = pd.read_csv(run / "scores.csv")
    S["arm"] = S["struct"] + "/" + S["length"]
    rng = np.random.default_rng(0)
    lines = [f"# Season matrix, structure x refit length ({S['building'].nunique()} buildings)\n",
             "arm = structure / refit length. Rows: training season; columns: test season one "
             "year later, run = the runs' test window (22 Dec - 21 Jan; winter training overlaps "
             "it). 24 h RMSE (K), median over buildings.\n"]  # fmt: skip
    for v in (None, 0, 1):
        g = S if v is None else S[S["vent"] == v]
        lab = "all" if v is None else f"vent {v}"
        for arm in ARMS:
            t = g[g["arm"] == arm].pivot_table("24h", "train", "test", "median")
            t = t.reindex(index=["year"] if arm.endswith("/year") else SEASONS, columns=COLS)
            lines += [f"\n## {arm}, {lab}\n", md(t.round(3))]
    p = S.pivot_table("24h", ["building", "vent", "train", "test"], "arm").reset_index()
    rows = {}
    for name, (a, b) in RATIOS.items():
        r = p.assign(r=p[a] / p[b])
        for v in (None, 0, 1):
            x = r if v is None else r[r["vent"] == v]
            rows[(name, "all" if v is None else f"vent {v}")] = summary(x, rng)
        t = r.pivot_table("r", "train", "test", "median").reindex(index=SEASONS, columns=COLS)
        lines += [f"\n## Ratio {name} ({a} / {b}), median of per-building ratios\n",
                  md(t.round(3))]  # fmt: skip
    t = pd.DataFrame(rows).T
    t.index = [" / ".join(i) for i in t.index]
    lines += ["\n## Summary (median [95 % CI], share improved)\n", md(t)]
    sec = S.drop_duplicates(["building", "train", "arm"]).groupby("arm")["seconds"]
    lines += ["\n## Fit time (s)\n", md(sec.agg(["median", "sum"]).round(0))]
    (run / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
