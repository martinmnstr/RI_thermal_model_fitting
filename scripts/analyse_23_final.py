# %% [markdown]
# Final statistics runs 23 + 26 (notes/22 sec. 10-11, notes/25k): 432 simulated buildings (samples
# sA..sL in run 23, sM..sX in run 26; one per age x mass x ventilation cell), three trees per
# building, paired:
#   4w        plain 4-week tree (run 12 fin_a..d, run 13 fin_e..l / rest_*), the reference
#   12w       plain 12-week tree, no prior (runs 23 / 26 w12_plain)
#   12w+aug   12-week tree with four + condp moves and the UA / solar prior (runs 23 / 26 w12_aug)
# Column "set": 23 or 26 (which run the 12-week trees come from), to check the two halves agree.
# Accuracy per test window (test / late / next) and on their mean: kstep_w and RMSE at 15 min /
# 1 h / 6 h / 24 h. Per-building ratios with median, bootstrap 95 % CI of the median, share of
# buildings improved and a two-sided sign test; split by ventilation, mass, age and sample.
# Also structure (shape, Jaccard of the signature), elements chosen, tree length and compute.
# Run: python scripts/analyse_23_final.py <out dir>   (writes tables.md, trees.csv)

# %%
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import analyse_22_struct as st  # noqa: E402
import analyse_22_year as yr  # noqa: E402
import explore_10_residuals as r10  # noqa: E402

from rcfit.models import network_from_dict  # noqa: E402

RUN12 = Path("runs/20261020_002844_12_final")
RUN13 = Path("runs/20261020_010857_13_full")
RUN23 = Path("runs/20261022_235039_23_final_w12")
RUN26 = Path("runs/20261127_233133_26_w12_more")
METRICS = {"loss_kstep_w": "kstep_w", **{k: v for k, v in st.HZ.items()}}
WINS = {"test": "test", "test_late": "late", "test_next": "next"}
PAIRS = (("12w", "4w"), ("12w+aug", "4w"), ("12w+aug", "12w"))
N_BOOT = 2000


def group_of(run: Path, d: dict) -> tuple[str, str] | None:
    """(group, sample) of a tree, None for trees outside the comparison."""
    if run in (RUN12, RUN13) and d["name"].startswith("fin_"):
        return "4w", "s" + d["name"][-1].upper()
    if run == RUN13 and d["name"].startswith("rest_"):
        return "4w", d["name"]
    if run in (RUN23, RUN26):
        return {"w12_plain": "12w", "w12_aug": "12w+aug"}[d["name"]], d["buildings"]
    return None


def load() -> tuple[pd.DataFrame, dict]:
    rows, sig = [], {}
    for run in (RUN12, RUN13, RUN23, RUN26):
        for f in sorted((run / "trees").glob("B_*.json")):
            d = json.loads(f.read_text())
            g = group_of(run, d) if d.get("done") else None
            if g is None:
                continue
            b = Path(d["path"]).stem
            net = network_from_dict(d["network"])
            row = {"group": g[0], "sample": g[1], "building": b,
                   "set": {RUN23: 23, RUN26: 26}.get(run, 0),
                   **{k: re.search(rf"{k}(\w+?)_", b).group(1) for k in ("age", "mass", "vent")},
                   "steps": len(d["steps"]), "core_h": d.get("seconds_total", np.nan) / 3600,
                   "n_four": sum(e.startswith("four@") for e in net.augment),
                   "n_condp": sum(e.startswith("condp@") for e in net.augment),
                   **st.shape(net, d["params"])}  # fmt: skip
            for w, wl in WINS.items():
                for k, m in METRICS.items():
                    row[f"{m}@{wl}"] = d[w][k]
            for m in METRICS.values():
                row[f"{m}@mean"] = np.mean([row[f"{m}@{wl}"] for wl in WINS.values()])
            if (g[0], b) in sig:  # one 4-week tree per building, run 12 first
                continue
            rows.append(row)
            sig[(g[0], b)] = yr.signature(d)
    return pd.DataFrame(rows), sig


def sign_p(k: int, n: int) -> float:
    """Two-sided exact sign test, k successes of n."""
    if n == 0:
        return np.nan
    tail = sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2**n
    return min(1.0, 2 * tail)


def summary(r: pd.Series, rng: np.random.Generator) -> dict:
    r = r.dropna().to_numpy()
    if len(r) == 0:
        return {"n": 0}
    boot = np.median(rng.choice(r, (N_BOOT, len(r))), axis=1)
    k = int((r < 1).sum())
    return {"n": len(r), "median": np.median(r), "ci_lo": np.quantile(boot, 0.025),
            "ci_hi": np.quantile(boot, 0.975), "improved": k / len(r),
            "sign_p": sign_p(k, len(r))}  # fmt: skip


def ratios(T: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    A = T[T["group"] == a].set_index("building")
    B = T[T["group"] == b].set_index("building")
    idx = A.index.intersection(B.index)
    cols = [c for c in T.columns if "@" in c]
    R = A.loc[idx, cols] / B.loc[idx, cols]
    return pd.concat([A.loc[idx, ["sample", "set", "age", "mass", "vent"]], R], axis=1)


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    T, sig = load()
    T.to_csv(out / "trees.csv", index=False)
    common = set.intersection(
        *(set(T.loc[T["group"] == g, "building"]) for g in ("4w", "12w", "12w+aug"))
    )
    T = T[T["building"].isin(common)]
    rng = np.random.default_rng(0)
    md = [
        "# Final runs 23 + 26: 12-week plain and augmented trees vs 4-week plain trees\n",
        f"{len(common)} buildings with all three trees (samples sA..sX, one per age x mass x "
        "ventilation cell). Ratio = per-building error a / b; median with bootstrap 95 % CI, "
        "share of buildings with ratio < 1, two-sided sign test. Windows: test (4 weeks after "
        "validation), late (+4 weeks), next (next season); mean = mean of the three errors.\n",
    ]
    hz = list(METRICS.values())
    for a, b in PAIRS:
        R = ratios(T, a, b)
        rows = {}
        for wl in (*WINS.values(), "mean"):
            for m in hz:
                rows[f"{m} {wl}"] = summary(R[f"{m}@{wl}"], rng)
        md.append(f"\n## {a} / {b}, all buildings\n\n" + r10.md(pd.DataFrame(rows).T) + "\n")
        for by in ("vent", "set", "mass", "age", "sample"):
            t = R.groupby(by)[[f"{m}@mean" for m in hz]].median()
            t.columns = hz
            t.insert(0, "n", R.groupby(by).size())
            t.insert(
                1, "improved kstep_w", R.groupby(by)["kstep_w@mean"].apply(lambda x: (x < 1).mean())
            )
            md.append(
                f"\n### {a} / {b} by {by} (median ratio, mean over windows)\n\n" + r10.md(t) + "\n"
            )
    for wl in ("test", "next"):
        t = T.groupby(["vent", "group"])[[f"{m}@{wl}" for m in hz]].median()
        t.columns = hz
        md.append(f"\n## Absolute errors, window {wl} (median, K)\n\n" + r10.md(t) + "\n")
    shp = [
        "hidden",
        "floors",
        "edges",
        "zz_edges",
        "amb_edges",
        "phys_params",
        "params",
        "steps",
        "core_h",
    ]
    for by in (["group"], ["vent", "group"]):
        t = T.groupby(by)[shp].median()
        md.append(
            f"\n## Structure, tree length and compute by {' x '.join(by)} (medians)\n\n"
            + r10.md(t)
            + "\n"
        )
    t = T.groupby("group")["core_h"].sum().to_frame("total core-h")
    md.append("\n## Total compute\n\n" + r10.md(t) + "\n")
    aug = T[T["group"] == "12w+aug"]
    g = aug.groupby("vent")
    t = g[["elements", "n_four", "n_condp"]].median()
    t["share with four"] = g["n_four"].apply(lambda x: (x > 0).mean())
    t["share with condp"] = g["n_condp"].apply(lambda x: (x > 0).mean())
    t["share none"] = g["elements"].apply(lambda x: (x == 0).mean())
    md.append(
        "\n## Elements in the augmented 12-week trees (medians per tree, shares of trees)\n\n"
        + r10.md(t)
        + "\n"
    )
    rows = {}
    for a, b in (("4w", "12w"), ("4w", "12w+aug"), ("12w", "12w+aug")):
        for v in ("0", "1", None):
            bl = [x for x in common if v is None or f"vent{v}_" in x]
            rows[(f"{a} vs {b}", "all" if v is None else f"vent {v}")] = {
                "n": len(bl),
                "jaccard": np.mean([yr.jaccard(sig[(a, x)], sig[(b, x)]) for x in bl]),
            }
    t = pd.DataFrame(rows).T
    t.index = [" / ".join(i) for i in t.index]
    md.append(
        "\n## Structure Jaccard (zone-zone, zone-ambient edges, floors; mean)\n\n"
        + r10.md(t)
        + "\n"
    )
    (out / "tables.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
