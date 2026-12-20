# %% [markdown]
# Comparison of the unknown-input approaches on one set and one window (notes/25l, owner
# 2026-12-02): aug24 (24 run-12 buildings, 12 per ventilation type), test window only.
# Ratio per building to its plain reference, median by ventilation type:
#   - refits of the fixed run-12 structure (run 16 cache: elements, neural elements, post-hoc
#     ridge / GRU; run 22_ideas + 27 caches: oracle inputs, restricted G^p + prior) -> ratio
#     to the plain refit of the same source ("base");
#   - run 28 grid (owner 2026-12-03): every element alone and in combination, with and without
#     the UA prior, refitted on the fixed run-12 structures -> ratio to the run-28 plain refit
#     (g_base) of the same building;
#   - trees with elements in the search (runs 14, 22, 22b, 22e, 22i, 28) -> ratio to the plain
#     run-12 tree.
# Physics (run 28 grid and trees): steady-state UA incl. the daily mean conductance of G^d / G^p
# [W/K] and the summed solar aperture [m2] (explore_22_absorb.physics).
# Cost: compute of search + refit relative to the plain search, median per building.
# No fitting. Run: uv run --no-sync python scripts/analyse_25l_aug_compare.py
#   (runs/<date>_25l_aug_compare/{rows.csv, tables.md})

# %%
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import explore_22_absorb as a22  # noqa: E402
import explore_22_ideas as i22  # noqa: E402
from explore_12_yearfit import md  # noqa: E402

from rcfit.models import network_from_dict  # noqa: E402
from rcfit.runs import load_config, make_run_dir  # noqa: E402

RUNS = Path("runs")
R12 = RUNS / "20261020_002844_12_final"
R16 = RUNS / "20261020_214234_16_nn_augment"
AUG12 = R12 / "analysis" / "augment" / "cache"
IDEAS = [RUNS / "20261021_184847_22_ideas" / "cache",
         *(r / "cache" for r in sorted(RUNS.glob("*_27_oracle24")))]  # fmt: skip
HZ = {"1": "15 min", "4": "1 h", "24": "6 h", "96": "24 h"}

# label, family, source, variant (or tree run, tree name)
POST16 = {
    "rw_osc": ("Disturbance states rw + osc", "after the search"),
    "ou_osc": ("Disturbance states ou + osc", "after the search"),
    "four": ("Daily heat q^d", "after the search"),
    "cond": ("Daily conductance G^d", "after the search"),
    "four_cond": ("q^d + G^d", "after the search"),
    "rw_osc_cond": ("rw + osc + G^d", "after the search"),
    "mlp": ("Neural element (MLP)", "after the search"),
    "base+ridge": ("Ridge corrector", "post-hoc"),
    "base+gru": ("GRU corrector", "post-hoc"),
}
IDEAS_V = {
    "o_both": ("True window + gains", "oracle"),
    "o_bothp": ("Their hour-of-day profiles", "oracle"),
    "four_condp_ub": ("q^d + G^p + UA prior", "after the search"),
}
GRID28 = next(RUNS.glob("*_28_aug_grid")) / "cache"
G28 = {
    "g_base": ("Plain refit (check vs run-12 tree)", "check"),
    "g_four": ("q^d", "after the search"),
    "g_cond": ("G^d", "after the search"),
    "g_condp": ("G^p", "after the search"),
    "g_rwosc": ("States rw + osc", "after the search"),
    "g_four_cond": ("q^d + G^d", "after the search"),
    "g_four_condp": ("q^d + G^p", "after the search"),
    "g_rwosc_four": ("States + q^d", "after the search"),
    "g_rwosc_cond": ("States + G^d", "after the search"),
    "g_rwosc_four_cond": ("States + q^d + G^d", "after the search"),
    "g_base_pr": ("Plain + prior", "after the search"),
    "g_four_cond_pr": ("q^d + G^d + prior", "after the search"),
    "g_four_condp_pr": ("q^d + G^p + prior", "after the search"),
    "g_rwosc_cond_pr": ("States + G^d + prior", "after the search"),
}
TREES = {
    ("14_augtree", "aug_moves"): ("All five as moves", "in the search"),
    ("14_augtree", "aug_start"): ("rw + osc from the start", "in the search"),
    ("14_augtree", "aug_start_cond"): ("rw + osc + G^d from the start", "in the search"),
    ("22_augtree_prior", "plain_prior"): ("plain + prior", "in the search"),
    ("22b_augtree_prior16", "plain_prior"): ("plain + prior", "in the search"),
    ("22_augtree_prior", "aug_fcond_prior"): ("q^d + G^d moves + prior", "in the search"),
    ("22b_augtree_prior16", "aug_fcond_prior"): ("q^d + G^d moves + prior", "in the search"),
    ("22_augtree_prior", "aug_fc_prior"): ("q^d + G^p moves + prior", "in the search"),
    ("22b_augtree_prior16", "aug_fc_prior"): ("q^d + G^p moves + prior", "in the search"),
    ("28_augtree_noprior", "aug_fcond"): ("q^d + G^d moves", "in the search"),
    ("28_augtree_noprior", "aug_fc"): ("q^d + G^p moves", "in the search"),
    ("22e_len24", "w12_plain"): ("12 weeks, plain (12w)", "12 weeks"),
    ("22i_w12_aug", "w12_fc_prior"): ("12 weeks + q^d + G^p + prior (12w+)", "12 weeks"),
}


def vent_of(path: str) -> int:
    return int(re.search(r"vent(\d)", path).group(1))


def plain_trees(want: set[str]) -> dict:
    out = {}
    for f in sorted((R12 / "trees").glob("B_fin_*.json")):
        d = json.loads(f.read_text())
        if d.get("done") and Path(d["path"]).name in want:
            out[Path(d["path"]).stem] = d
    return out


def row(label, family, building, vent, r: dict, ref: dict, cost: float, phys=None) -> dict:
    ph = {"UA": phys["UA_ss_tot"], "Aw": phys["Aw_sum"]} if phys else {}
    return {"approach": label, "family": family, "building": building, "vent": vent,
            **{h: r[k] / ref[k] for k, h in HZ.items()},
            "kstep_w": r.get("kw", float("nan")) / ref.get("kw", float("nan")),
            "cost": cost, **ph}  # fmt: skip


def physics(net, p: dict) -> dict:
    try:
        return a22.physics(net, p)
    except Exception:  # singular system etc.
        return {"UA_ss_tot": float("nan"), "Aw_sum": float("nan")}


def main() -> None:
    want = {f"{b}.csv" for b in load_config("configs/14_augtree.yaml")["B"]["sets"]["aug24"]}
    plain = plain_trees(want)
    # cache names are "<Use id>_<block>" (one Use id occurs in two blocks of aug24)
    stem_of = {f"{re.search(r'Use\d+', k).group(0)}_{d['name']}": k for k, d in plain.items()}
    sec = {k: d["seconds_total"] for k, d in plain.items()}
    rows = []

    # run 16: refits of the fixed structures, test window
    R = pd.read_csv(R16 / "results.csv")
    R = R[R["window"] == "test"]
    R["b"] = R["building"].map(stem_of)
    R = R[R["b"].notna()]
    base = R[R["variant"] == "base"].set_index("b")
    for v, (lab, fam) in POST16.items():
        for _, x in R[R["variant"] == v].iterrows():
            ref = base.loc[x["b"]]
            r = {k: x[f"rmse_{k}"] for k in HZ}
            rf = {k: ref[f"rmse_{k}"] for k in HZ}
            rows.append(row(lab, fam, x["b"], int(x["vent"]), r, rf,
                            (sec[x["b"]] + x["seconds"]) / sec[x["b"]]))  # fmt: skip

    # oracle and restricted refits (22_ideas, 27): reference = run-12 plain refit
    b12 = {}
    for f in AUG12.glob("*__base.json"):
        x = json.loads(f.read_text())
        b12[x["building"]] = x
    for c in IDEAS:
        for f in sorted(c.glob("*.json")):
            x = json.loads(f.read_text())
            if "error" in x or x["variant"] not in IDEAS_V:
                continue
            b = stem_of.get(x["building"])
            if b is None:
                continue
            lab, fam = IDEAS_V[x["variant"]]
            rows.append(row(lab, fam, b, x["vent"], x["scores"]["test"],
                            b12[x["building"]]["scores"]["test"],
                            (sec[b] + x.get("seconds", 0)) / sec[b]))  # fmt: skip

    # run 28 grid: reference = g_base refit of the same building (g_base itself: plain tree)
    g28 = {}
    for f in sorted(GRID28.glob("*.json")):
        x = json.loads(f.read_text())
        g28[(x["building"], x["variant"])] = x
    for (bld, v), x in g28.items():
        if "error" in x or v not in G28:
            continue
        lab, fam = G28[v]
        b = stem_of[bld]
        d = json.loads(Path(x["tree"]).read_text())
        net = replace(network_from_dict(d["network"]), augment=x["network"]["augment"],
                      disturb=i22.DISTURB.get(v, ()))  # fmt: skip
        if v == "g_base":
            ref = {k: plain[b]["test"][f"rmse_{k}"] for k in HZ}
        else:
            ref = g28[(bld, "g_base")]["scores"]["test"]
        rows.append(row(lab, fam, b, x["vent"], x["scores"]["test"], ref,
                        (sec[b] + x["seconds"]) / sec[b], physics(net, x["params"])))  # fmt: skip

    # trees with elements in the search: reference = plain run-12 tree
    for (run, name), (lab, fam) in TREES.items():
        rd = next(RUNS.glob(f"*_{run}"))
        for f in sorted((rd / "trees").glob(f"B_{name}_kstep_w_*.json")):
            d = json.loads(f.read_text())
            b = Path(d["path"]).stem
            if not d.get("done") or b not in plain:
                continue
            p = plain[b]
            r = {k: d["test"][f"rmse_{k}"] for k in HZ} | {"kw": d["test"]["loss_kstep_w"]}
            rf = {k: p["test"][f"rmse_{k}"] for k in HZ} | {"kw": p["test"]["loss_kstep_w"]}
            ph = physics(network_from_dict(d["network"]), d["params"])
            rows.append(row(lab, fam, b, vent_of(d["path"]), r, rf,
                            d["seconds_total"] / sec[b], ph))  # fmt: skip
    for b, p in plain.items():  # physics of the plain trees (ratio 1 by definition)
        r = {k: p["test"][f"rmse_{k}"] for k in HZ} | {"kw": p["test"]["loss_kstep_w"]}
        rows.append(row("Plain tree", "reference", b, vent_of(p["path"]), r, r, 1.0,
                        physics(network_from_dict(p["network"]), p["params"])))  # fmt: skip

    T = pd.DataFrame(rows)
    run = make_run_dir({"name": "25l_aug_compare", "set": "aug24", "window": "test"})
    T.to_csv(run / "rows.csv", index=False)
    order = list(dict.fromkeys(T["approach"]))
    cols = ["kstep_w", *HZ.values()]
    g = T.groupby(["family", "approach"], sort=False)
    out = g[cols + ["cost", "UA", "Aw"]].median().round(3)
    out.insert(0, "n", g["building"].nunique())
    by_v = T.groupby(["family", "approach", "vent"], sort=False)[["15 min", "24 h", "UA"]]
    by_v = by_v.median()
    by_v = by_v.unstack("vent").round(3)
    by_v.columns = [f"{h} {'nat' if v == 0 else 'mech'}" for h, v in by_v.columns]
    text = (
        "# Unknown-input approaches, aug24, test window\n\nMedian of per-building ratios to the "
        "plain reference (refits: plain refit of the same source; trees: plain run-12 tree). "
        "UA: steady-state envelope conductance incl. daily mean G [W/K], Aw: solar aperture [m2]. "
        "cost = (search + refit) / plain search compute. Natural / mechanical in the second "
        f"table. Order: {', '.join(order)}.\n\n" + md(out) + "\n\n" + md(by_v) + "\n"
    )
    (run / "tables.md").write_text(text)
    print(text, run)


if __name__ == "__main__":
    main()
