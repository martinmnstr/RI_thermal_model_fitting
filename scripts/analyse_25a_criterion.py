# %% [markdown]
# Report check 25a (notes/25a_report_verify_criterion.md): does kstep_w tell the same story as the
# 24 h RMSE? For every comparison the report makes, the median per-building ratio at 15 min, 1 h,
# 6 h, 24 h and of kstep_w, pooled and by ventilation, and the absolute levels of @tab-levels.
# No fitting, except kstep_w of the post-hoc element refits (cache of run 12 analysis/augment),
# which the cache does not store (one filter pass per building, variant and window).
#   (a) 22k fixed models: nll / kstep_w, kstep / kstep_w per model
#   (b) 22j search criteria vs the run-12 kstep_w tree
#   (c) final vs start model of the runs 12 + 13 trees (test window only: path_tests)
#   (d) 22d / 22e training length vs the 4-week tree
#   (e) run 23 pairs per window
#   (f) elements in the search (runs 14 + 15) vs after it (run 12 refits), vs the plain tree
#   (g) post-hoc ridge / GRU vs their base (run 16; ridge also run 12 analysis/augment)
# Run: python scripts/analyse_25a_criterion.py  (writes runs/<date>_25a_criterion/)

# %%
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import explore_10_residuals as r10  # noqa: E402
import explore_12_augment as e12  # noqa: E402

from rcfit.fit import loss_value  # noqa: E402
from rcfit.models import network_from_dict  # noqa: E402
from rcfit.runs import load_config, make_run_dir  # noqa: E402

RUNS = Path("runs")
R12 = RUNS / "20261020_002844_12_final"
R13 = RUNS / "20261020_010857_13_full"
R14 = RUNS / "20261020_013619_14_augtree"
R15 = RUNS / "20261020_114831_15_augtree72"
R16 = RUNS / "20261020_214234_16_nn_augment"
R22D = RUNS / "20261022_002736_22d_year24"
R22E = RUNS / "20261022_002938_22e_len24"
R22J = RUNS / "20261022_170632_22j_nll_trees"
R22K = RUNS / "20261022_170633_22k_fixedmodels"
R23 = RUNS / "20261022_235039_23_final_w12"
CACHE12 = R12 / "analysis" / "augment" / "cache"
MET = ["15min", "1h", "6h", "24h", "kstep_w"]
KEYS = {"rmse_1": "15min", "rmse_4": "1h", "rmse_24": "6h", "rmse_96": "24h"}
WINS = {"test": "test", "test_late": "late", "test_next": "next"}
RNG = np.random.default_rng(0)
TOL = 0.02  # |ratio - 1| below this counts as "no change" for the direction check


# %% loading: one row per (group, building, window)
def vent_of(path: str) -> int:
    return int(re.search(r"vent(\d)", path).group(1))


def tree_rows(run: Path, group_of) -> list[dict]:
    """Finished trees of a run; group_of(d) -> group name or None (skip)."""
    rows = []
    for f in sorted((run / "trees").glob("*.json")):
        d = json.loads(f.read_text())
        g = group_of(d) if d.get("done") else None
        if g is None:
            continue
        b, base = Path(d["path"]).stem, {"group": g, "real": "/sim/" not in d["path"]}
        base |= {"building": b, "vent": vent_of(b), "rooms": len(d["rooms"])}
        for w, wl in WINS.items():
            if d.get(w):
                m = {lab: d[w][k] for k, lab in KEYS.items()} | {"kstep_w": d[w]["loss_kstep_w"]}
                rows.append(base | {"window": wl} | m)
        st = (d.get("path_tests") or {}).get("start")
        if st and g == "4w":
            m = {lab: st[k] for k, lab in KEYS.items()} | {"kstep_w": st["loss_kstep_w"]}
            rows.append(base | {"group": "4w:start", "window": "test"} | m)
    return rows


def load_trees() -> pd.DataFrame:
    rows = tree_rows(R12, lambda d: "4w" if d["name"].startswith("fin_") else None)
    rows += tree_rows(R13, lambda d: "4w")
    rows += tree_rows(R22J, lambda d: f"22j:{d['name']}")
    rows += tree_rows(R22D, lambda d: f"22d:{d['name']}")
    rows += tree_rows(R22E, lambda d: f"22e:{d['name']}")
    rows += tree_rows(R23, lambda d: {"w12_plain": "12w", "w12_aug": "12w+aug"}[d["name"]])
    for run in (R14, R15):
        rows += tree_rows(run, lambda d: f"in:{d['name']}")
    T = pd.DataFrame(rows)
    # one 4-week tree per building, run 12 first (as figures_presentation.struct_1213)
    four = T["group"].isin(["4w", "4w:start"])
    first = T[four].drop_duplicates(["group", "building", "window"], keep="first")
    return pd.concat([first, T[~four]], ignore_index=True)


def load_22k() -> pd.DataFrame:
    d = pd.read_csv(R22K / "jobs.csv")
    d = d[(d["block"] == "A") & (d["kind"] == "fit") & (d["Use"] < 1000)]
    rows = []
    for _, r in d.iterrows():
        b = Path(r["path"]).stem
        for w in ("test", "next"):
            m = {lab: r[f"{w}_{k}"] for k, lab in KEYS.items()}
            rows.append({"group": f"22k:{r['model']}:{r['loss']}", "building": b, "vent": r["vent"],
                         "window": w, **m, "kstep_w": r[f"{w}_loss_kstep_w"]})  # fmt: skip
    return pd.DataFrame(rows)


def load_posthoc_elements() -> pd.DataFrame:
    """Plain run-12 structure refitted with elements (run 12 analysis/augment cache); kstep_w is
    recomputed per window (the cache stores only the RMSEs)."""
    rows = []
    for variant in ("four_cond", "rw_osc_cond"):
        for f in sorted(CACHE12.glob(f"*__{variant}.json")):
            x = json.loads(f.read_text())
            d = json.loads(Path(x["tree"]).read_text())
            disturb, augment = e12.VARIANTS[variant]
            net = replace(network_from_dict(d["network"]), disturb=disturb, augment=augment)
            B = e12.building(x["tree"], net)
            b = Path(d["path"]).stem
            for wl, (s, e) in d["test_windows"].items():
                sc = x["scores"][wl]
                ks = loss_value(
                    net, x["params"], B["y"][s:e], B["u"][s:e], r10.DT, "kstep_w", r10.W
                )
                rows.append({"group": f"post:{variant}", "building": b, "vent": vent_of(b),
                             "window": wl, **{lab: sc[k.split("_")[1]] for k, lab in KEYS.items()},
                             "kstep_w": ks})  # fmt: skip
    return pd.DataFrame(rows)


def load_correctors() -> pd.DataFrame:
    """Post-hoc correctors: run 16 (ridge and GRU, 24 buildings) and run 12 (ridge, 71)."""
    out = []
    for run, tag in ((R16, "16"), (R12 / "analysis" / "augment", "12")):
        r = pd.read_csv(run / "results.csv")
        r = r[r["variant"].isin(["base", "base+ridge", "base+gru"])]
        r = r.rename(
            columns={f"rmse_{h}": lab for h, lab in zip((1, 4, 24, 96), MET[:4], strict=True)}
        )
        r["group"] = f"{tag}:" + r["variant"]
        r["kstep_w"] = np.nan  # correctors predict four horizons only
        out.append(r[["group", "building", "vent", "window", *MET]])
    return pd.concat(out, ignore_index=True)


# %% ratios and tables
def with_mean(T: pd.DataFrame) -> pd.DataFrame:
    """Add window 'mean' = mean of the three windows' errors (as notes/22, notes/23)."""
    g = T[T["window"].isin(["test", "late", "next"])].groupby(["group", "building", "vent"])
    m = g[MET].mean()[g.size() == 3].reset_index()
    m["window"] = "mean"
    return pd.concat([T, m], ignore_index=True)


def ratio(T: pd.DataFrame, a: str, b: str, window: str) -> pd.DataFrame:
    A = T[(T["group"] == a) & (T["window"] == window)].set_index("building")
    B = T[(T["group"] == b) & (T["window"] == window)].set_index("building")
    idx = A.index.intersection(B.index)
    R = A.loc[idx, MET] / B.loc[idx, MET]
    R["vent"] = A.loc[idx, "vent"]
    return R


def direction(r: float) -> int:
    return 0 if np.isnan(r) or abs(r - 1) < TOL else int(np.sign(r - 1))


def block(R: pd.DataFrame) -> pd.DataFrame:
    """Median ratio pooled / natural / mechanical, with n and the direction check."""
    rows = {}
    for lab, sub in (
        ("pooled", R),
        ("natural", R[R["vent"] == 0]),
        ("mechanical", R[R["vent"] == 1]),
    ):
        med = sub[MET].median()
        k, h = direction(med["kstep_w"]), direction(med["24h"])
        flag = "" if np.isnan(med["kstep_w"]) or k == h else "DIFFERS"
        extra = {}
        for m in ("24h", "kstep_w"):
            x = sub[m].dropna().to_numpy()
            if len(x):
                boot = np.median(RNG.choice(x, (2000, len(x))), axis=1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                extra[f"{m} CI"] = f"[{lo:.3f}, {hi:.3f}]"
                extra[f"{m} <1"] = f"{(x < 1).mean():.0%}"
        rows[lab] = {"n": len(sub), **med.round(3).to_dict(), **extra, "kstep_w vs 24h": flag}
    return pd.DataFrame(rows).T


COMPARISONS = {  # name: [(a, b, windows)]
    "(a) 22k fixed models, loss / kstep_w": [
        (f"22k:{m}:{loss}", f"22k:{m}:kstep_w", ("test",))
        for loss in ("nll", "kstep")
        for m in ("S1", "S2", "S3", "M1", "M2")
    ],
    "(b) 22j search criterion / kstep_w tree (run 12)": [
        (f"22j:{g}", "4w", ("test", "mean")) for g in ("nll_val", "nll_lr", "kstep_val")
    ],
    "(c) final / start model, runs 12 + 13": [("4w", "4w:start", ("test",))],
    "(d) training length / 4 weeks (22d, 22e)": [
        (f"{g}", "4w", ("test", "mean"))
        for g in (
            "22e:w12_plain",
            "22e:w26_plain",
            "22d:year41_plain",
            "22d:year45_plain",
            "22d:year_plain",
        )  # fmt: skip
    ],
    "(e) run 23": [
        (a, b, ("test", "late", "next", "mean"))
        for a, b in (("12w", "4w"), ("12w+aug", "4w"), ("12w+aug", "12w"))
    ],
    "(f) elements in the search (runs 14 + 15) / after it (run 12 refits), each vs plain 4w": [
        (g, "4w", ("test", "mean"))
        for g in (
            "in:aug_moves",
            "in:aug_start",
            "in:aug_start_cond",
            "in:start_rwosc_moves_fourcond",
            "post:four_cond",
            "post:rw_osc_cond",
        )  # fmt: skip
    ],
    "(g) post-hoc corrector / its base": [
        (a, b, ("test", "mean"))
        for a, b in (
            ("16:base+ridge", "16:base"),
            ("16:base+gru", "16:base"),
            ("12:base+ridge", "12:base"),
        )  # fmt: skip
    ],
}


def levels(T: pd.DataFrame, groups: list[str], window: str = "test") -> pd.DataFrame:
    s = T[T["group"].isin(groups) & (T["window"] == window)].copy()
    s["sqrt_kstep_w"] = np.sqrt(s["kstep_w"])
    g = s.groupby(["group", "vent"])
    t = g[["15min", "1h", "6h", "24h", "sqrt_kstep_w"]].median().round(4)
    t.insert(0, "n", g.size())
    t.insert(1, "n_real", g["real"].sum() if "real" in s else 0)
    return t


# %% main
def main() -> None:
    out = make_run_dir({"name": "25a_criterion", "script": "scripts/analyse_25a_criterion.py"})
    T = pd.concat(
        [load_trees(), load_22k(), load_posthoc_elements(), load_correctors()], ignore_index=True
    )
    T.to_csv(out / "rows.csv", index=False)
    T = with_mean(T)
    md = [
        "# 25a: kstep_w vs horizon RMSE, all comparisons of the report\n",
        "Median of per-building ratios a / b (paired buildings). 'mean' = ratio of the mean error "
        f"over test / late / next. 'DIFFERS': kstep_w and 24 h move in different directions "
        f"(|ratio - 1| < {TOL} counts as no change).\n",
    ]
    for name, pairs in COMPARISONS.items():
        md.append(f"\n## {name}\n")
        for a, b, wins in pairs:
            for w in wins:
                md.append(
                    f"\n### {a} / {b}, window {w}\n\n" + r10.md(block(ratio(T, a, b, w))) + "\n"
                )
    aug24 = set(load_config("configs/14_augtree.yaml")["B"]["sets"]["aug24"])
    A = T[T["building"].isin(aug24)]
    md.append("\n## (f) on the aug24 subset only (as notes/22 sec. 6, F3.16)\n")
    for a, b, wins in COMPARISONS[next(k for k in COMPARISONS if k.startswith("(f)"))]:
        for w in wins:
            t = block(ratio(A, a, b, w))
            md.append(f"\n### aug24: {a} / {b}, window {w}\n\n" + r10.md(t) + "\n")
    four = T[(T["group"] == "4w") & (T["window"] == "test")]
    md.append("\n## Levels (median K, test window; sqrt_kstep_w = median of per-building sqrt)\n")
    md.append("\n### 4-week trees, runs 12 + 13, all\n\n" + r10.md(levels(T, ["4w"])) + "\n")
    sim = T[~T["real"].fillna(False).astype(bool)]
    md.append(
        "\n### 4-week trees, runs 12 + 13, simulated only\n\n" + r10.md(levels(sim, ["4w"])) + "\n"
    )
    b23 = set(T.loc[T["group"] == "12w+aug", "building"])
    s23 = T[T["building"].isin(b23)]
    md.append(
        "\n### run 23 buildings (216): 4w / 12w / 12w+aug\n\n"
        + r10.md(levels(s23, ["4w", "12w", "12w+aug"]))
        + "\n"
    )
    md.append(
        f"\n4-week trees: {four['building'].nunique()} buildings, real: "
        f"{sorted(four.loc[four['real'] == True, 'building'])}\n"  # noqa: E712
    )
    (out / "tables.md").write_text("\n".join(md))
    print(out)


if __name__ == "__main__":
    main()
