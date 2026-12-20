# %% [markdown]
# Augmentation in the search vs after the search (notes/22_augment_deep_dive.md, owner request):
# accuracy on all horizons (15 min / 1 h / 6 h / 24 h) and on the training criterion kstep_w
# (test windows test / late / next, mean), and the size and shape of the physical model:
# hidden nodes, floor nodes (heating enters a mass), edges, zone-zone edges, edges to ambient,
# physical parameters (C, R, Aw), elements, time constants. Groups (buildings of aug24 present
# in every group are compared pairwise; medians of per-building ratios to the plain tree):
#   12:plain         plain tree (run 12)
#   post:four_cond / post:rw_osc_cond   plain structure + elements refitted (explore_12 cache)
#   14:* / 17:* / 22:*   augmentation inside the search (trees)
# Run: python scripts/analyse_22_struct.py <out dir> <tree run dir>...  (writes tables.md, trees.csv)

# %%
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import explore_10_residuals as r10  # noqa: E402
import explore_12_augment as e12  # noqa: E402

from rcfit.fit import loss_value  # noqa: E402
from rcfit.models import AMB, PHYSICAL, network_from_dict  # noqa: E402
from rcfit.runs import load_config  # noqa: E402

W, DT = r10.W, r10.DT
CACHE12 = Path("runs/20261020_002844_12_final/analysis/augment/cache")
HZ = {"rmse_1": "15min", "rmse_4": "1h", "rmse_24": "6h", "rmse_96": "24h"}
WINS = ("test", "test_late", "test_next")


def shape(net, params: dict) -> dict:
    zz = sum(1 for a, b in net.edges if b != AMB and a < net.n_zones and b < net.n_zones)
    amb = sum(1 for a, b in net.edges if b == AMB)
    return {
        "hidden": net.n_hidden, "floors": sum(net.heat_node(i) != i for i in range(net.n_zones)),
        "edges": len(net.edges), "zz_edges": zz, "amb_edges": amb,
        "phys_params": sum(k.split("_")[0] in PHYSICAL for k in net.params),
        "elements": len(net.augment) + len(net.disturb), "params": len(net.params),
    }  # fmt: skip


def tree_rows(run: Path, label_of, want: set[str]) -> list[dict]:
    rows = []
    for f in sorted((run / "trees").glob("B_*.json")):
        d = json.loads(f.read_text())
        if not d.get("done") or Path(d["path"]).name not in want:
            continue
        net = network_from_dict(d["network"])
        row = {"group": label_of(d), "building": Path(d["path"]).stem,
               "vent": int(re.search(r"vent(\d)", d["path"]).group(1)),
               "kstep_w": np.mean([d[w]["loss_kstep_w"] for w in WINS if w in d]),
               **{lab: np.mean([d[w][k] for w in WINS if w in d]) for k, lab in HZ.items()},
               "struct_steps": sum(1 for s in d["steps"] if s.get("accepted") and not
                                   str(s["accepted"]).startswith(("aug", "phys"))),
               **shape(net, d["params"])}  # fmt: skip
        rows.append(row)
    return rows


def post_rows(want: set[str]) -> list[dict]:
    rows = []
    for variant in ("four_cond", "rw_osc_cond", "four", "rw_osc"):
        for f in sorted(CACHE12.glob(f"*__{variant}.json")):
            x = json.loads(f.read_text())
            d = json.loads(Path(x["tree"]).read_text())
            if Path(d["path"]).name not in want:
                continue
            disturb, augment = e12.VARIANTS[variant]
            from dataclasses import replace

            net = replace(network_from_dict(d["network"]), disturb=disturb, augment=augment)
            B = e12.building(x["tree"], net)
            ks = np.mean([loss_value(net, x["params"], B["y"][s:e], B["u"][s:e], DT, "kstep_w", W)
                          for s, e in d["test_windows"].values()])  # fmt: skip
            sc = x["scores"]
            rows.append({"group": f"post:{variant}", "building": Path(d["path"]).stem,
                         "vent": x["vent"], "kstep_w": ks,
                         **{lab: np.mean([sc[w][k.split("_")[1]] for w in sc]) for k, lab in HZ.items()},
                         "struct_steps": np.nan, **shape(net, x["params"])})  # fmt: skip
    return rows


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    want = {f"{b}.csv" for b in load_config("configs/14_augtree.yaml")["B"]["sets"]["aug24"]}
    rows = tree_rows(Path("runs/20261020_002844_12_final"),
                     lambda d: "12:plain" if d["name"].startswith("fin_") else None, want)  # fmt: skip
    rows = [r for r in rows if r["group"]]
    for run in sys.argv[2:]:
        num = Path(run).name.split("_")[2]
        rows += tree_rows(Path(run), lambda d, n=num: f"{n}:{d['name']}", want)
    rows += post_rows(want)
    T = pd.DataFrame(rows)
    T.to_csv(out / "trees.csv", index=False)
    plain = T[T["group"] == "12:plain"].set_index("building")
    num = [c for c in T.columns if c not in ("group", "building", "vent")]
    R = T.copy()
    for c in ("kstep_w", *HZ.values()):
        R[c] = T[c] / T["building"].map(plain[c])
    order = ["12:plain", *[g for g in T["group"].unique() if g != "12:plain"]]

    def med(df: pd.DataFrame, cols, vent=None) -> pd.DataFrame:
        sub = df if vent is None else df[df["vent"] == vent]
        g = sub.groupby("group")
        t = g[cols].median()
        t.insert(0, "n", g["building"].nunique())
        return t.loc[[o for o in order if o in t.index]]

    md = [
        "# Augmentation in the search vs after it: accuracy and physical structure\n",
        "Buildings of aug24 (n per group differs while runs are partial). Ratios = median of "
        "per-building test error / plain run-12 tree, mean over the windows test / late / next; "
        "kstep_w = the training criterion on the test windows; 15 min ... 24 h = RMSE of the "
        "forecasts at that horizon. post: = plain structure refitted with the elements "
        "(explore_12 cache); other groups = elements chosen / present during the search.\n",
    ]
    for vent, name in (
        (None, "all buildings"),
        (0, "natural ventilation"),
        (1, "mechanical ventilation"),
    ):
        md.append(
            f"\n## Accuracy relative to the plain tree, {name}\n\n"
            + r10.md(med(R, ["kstep_w", *HZ.values()], vent))
            + "\n"
        )
    shp = [
        "hidden",
        "floors",
        "edges",
        "zz_edges",
        "amb_edges",
        "phys_params",
        "elements",
        "params",
    ]
    for vent, name in (
        (None, "all buildings"),
        (0, "natural ventilation"),
        (1, "mechanical ventilation"),
    ):
        md.append(
            f"\n## Physical structure (medians of counts), {name}\n\n"
            + r10.md(med(T, shp, vent))
            + "\n"
        )
    d = T.copy()
    for c in shp:
        d[c] = T[c] - T["building"].map(plain[c])
    md.append(
        "\n## Structure change relative to the plain tree (median of per-building differences)\n\n"
        + r10.md(med(d, shp))
        + "\n"
    )
    (out / "tables.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
