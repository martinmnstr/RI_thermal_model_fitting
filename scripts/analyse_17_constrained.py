# %% [markdown]
# Analysis of run 17 (notes/21_constrained_augment.md): augmentation restricted to what
# the RC physics cannot express. Works on partial results (finished fits / trees only).
#   A (fixed run-12 structures, scripts/explore_17_constrained.py):
#     python scripts/analyse_17_constrained.py --fixed runs/<date>_17_constrained_fixed
#   B (in the search, configs/17_augtree_constrained.yaml):
#     python scripts/analyse_17_constrained.py --search runs/<date>_17_augtree_constrained \
#         runs/<date>_14_augtree runs/<date>_12_final
# Writes <run>/analysis/{tables.md, *.csv, *.png}.
# Physicality: UA_env = direct envelope conductance sum 1/R over the *_amb edges [W/K],
# UA_tot = UA_env + daily mean H of cond / condp [W/K], C_hid = capacity of the hidden
# masses [kWh/K], tau_max = slowest time constant of the thermal nodes [h], el_max = the
# largest rms element heat flow over rooms and elements [kW] (A only).

# %%
import json
import re
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from rcfit.augment import conductance  # noqa: E402
from rcfit.models import AMB, network_from_dict, system  # noqa: E402

warnings.filterwarnings("ignore")
H = {"1": "15min", "4": "1h", "24": "6h", "96": "24h"}
PHYS = ["UA_env", "UA_tot", "C_hid", "tau_max"]
DAY = np.arange(0, 24, 0.25)
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def md(df: pd.DataFrame) -> str:
    def cell(v: object) -> str:
        return f"{v:.3g}" if isinstance(v, float) else str(v)

    head = ["", *map(str, df.columns)]
    rows = [[str(i), *map(cell, x)] for i, x in zip(df.index, df.to_numpy(), strict=True)]
    return "\n".join("| " + " | ".join(x) + " |" for x in [head, ["---"] * len(head), *rows])


def physical(net, params: dict) -> dict:
    """UA_env, UA_tot [W/K], C_hid [kWh/K], tau_max [h] of a fitted network (module doc)."""
    ua = 1000 * sum(1 / params[net.edge_name(e)] for e in net.edges if e[1] == AMB)
    hc = sum(1000 * conductance(net, params, DAY, k).mean(0).sum() for k in ("cond", "condp"))
    p = {k: torch.tensor(v, dtype=torch.float64) for k, v in params.items()}
    with torch.no_grad():
        A = system(net, p)[0][: net.n_nodes, : net.n_nodes].numpy()
    lam = np.abs(np.linalg.eigvals(A).real)
    chid = sum(params[f"C_h{k}"] for k in range(net.n_hidden))
    return {"UA_env": ua, "UA_tot": ua + hc, "C_hid": chid, "tau_max": 1 / lam.min()}


def vent(path: str) -> str:
    return "vent" + re.search(r"vent(\d)", path).group(1)


# %% A: fixed structures
def fixed_report(run: Path) -> None:
    from explore_17_constrained import VARIANTS

    rows, errors = [], []
    for f in sorted((run / "cache").glob("*.json")):
        x = json.loads(f.read_text())
        if "error" in x:
            errors.append(f"{f.name}: {x['error'].strip().splitlines()[-1]}")
            continue
        d = json.loads(Path(x["tree"]).read_text())
        net = network_from_dict({**d["network"], **x["network"]})
        flows = [
            v
            for e in x["elements"]
            for k, v in e.items()
            if k.endswith("_kW") and k != "heat_rms_kW" and "amp" not in k
        ]
        row = {
            "building": x["building"],
            "variant": x["variant"],
            "group": vent(d["path"]),
            **physical(net, x["params"]),
            "el_max": max(flows, default=0.0),
            "val_loss": x["val_loss"],
            "seconds": x["seconds"],
        }
        row |= {f"rmse_{lab}": x["scores"]["test"][h] for h, lab in H.items()}
        rows.append(row)
    R = pd.DataFrame(rows)
    out_dir = run / "analysis"
    out_dir.mkdir(exist_ok=True)
    R.to_csv(out_dir / "results.csv", index=False)
    out = [
        f"# Run 17 A: restricted augmentation on fixed run-12 structures ({run.name})\n",
        f"{len(R)} fits ({R['building'].nunique()} buildings), {len(errors)} errors.\n",
    ]
    base = R[R["variant"] == "base"].set_index("building")
    cols = [f"rmse_{lab}" for lab in H.values()]
    for c in [*cols, *PHYS]:
        R[f"r_{c}"] = R[c] / R["building"].map(base[c])
    order = [v for v in VARIANTS if v in set(R["variant"])]
    for grp, sub in [("all", R), *R.groupby("group")]:
        g = sub.groupby("variant")
        t = pd.DataFrame(
            {
                "n": g.size(),
                **{c: g[c].median() for c in cols},
                **{f"/base {c[5:]}": g[f"r_{c}"].median() for c in cols},
            }
        ).loc[order]
        out.append(
            f"\n## Test RMSE [K], medians, {grp}\n\nRatio columns: median of the "
            f"per-building ratio to the base refit.\n\n{md(t)}\n"
        )
    g = R.groupby("variant")
    t = pd.DataFrame(
        {
            "n": g.size(),
            **{c: g[c].median() for c in PHYS},
            **{f"/base {c}": g[f"r_{c}"].median() for c in PHYS},
            "el_max_kW": g["el_max"].median(),
            "CV UA_env": g["UA_env"].std() / g["UA_env"].mean(),
        }
    ).loc[order]
    out.append(
        f"\n## Physicality (all buildings), medians\n\nUA in W/K, C_hid kWh/K, tau_max h; "
        f"/base = median per-building ratio to the base refit.\n\n{md(t)}\n"
    )
    if errors:
        out.append("\n## Errors\n\n" + "\n".join(f"- {e}" for e in errors) + "\n")
    (out_dir / "tables.md").write_text("\n".join(out))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for a, c, lab in zip(
        ax,
        ["r_rmse_24h", "r_UA_env", "r_UA_tot"],
        ["24 h RMSE / base", "UA_env / base", "UA_tot / base"],
        strict=True,
    ):
        data = [R.loc[R["variant"] == v, c].dropna() for v in order]
        a.boxplot(data, vert=False, tick_labels=order, showfliers=True)
        a.axvline(1, color="k", lw=0.8)
        a.set_xscale("log")
        a.set_xlabel(lab)
    fig.tight_layout()
    fig.savefig(out_dir / "fixed_ratios.png", dpi=130)
    print(f"wrote {out_dir / 'tables.md'}")


# %% B: in the search
def tree_rows(run: Path, pattern: str, label: str | None, keep: set[str]) -> list[dict]:
    rows = []
    for f in sorted((run / "trees").glob(pattern)):
        try:
            d = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        stem = Path(d["path"]).stem
        if stem not in keep or not d.get("done") or "params" not in d:
            continue
        net = network_from_dict(d["network"])
        acc = [s["accepted"] for s in d["steps"] if s["phase"] != "phys" and s["accepted"]]
        row = {
            "group": label or d["name"],
            "building": stem,
            "vent": vent(d["path"]),
            "struct_steps": sum(not a.startswith("aug ") for a in acc),
            "aug_steps": sum(a.startswith("aug ") for a in acc),
            "hidden": net.n_hidden,
            "edges": len(net.edges),
            "elements": ",".join([*net.disturb, *net.augment]),
            **physical(net, d["params"]),
        }
        row |= {f"rmse_{lab}": (d.get("test") or {}).get(f"rmse_{h}") for h, lab in H.items()}
        rows.append(row)
    return rows


def search_report(run: Path, run14: Path, run12: Path) -> None:
    keep = {Path(p).stem for p in json.loads((run / "buildings.json").read_text())["constr8"]}
    rows = tree_rows(run, "B_*.json", None, keep)
    rows += tree_rows(run14, "B_aug_moves_kstep*.json", "r14 aug_moves", keep)
    rows += tree_rows(run14, "B_aug_start_kstep*.json", "r14 aug_start", keep)
    rows += tree_rows(run12, "B_fin_[abcd]_*.json", "r12 plain", keep)
    for extra in sys.argv[5:]:  # further reference runs (e.g. run 17 B): groups keep their names
        rows += tree_rows(Path(extra), "B_*.json", None, keep)
    T = pd.DataFrame(rows)
    own = [g for g in T["group"].unique() if g not in ("r12 plain", "r14 aug_moves", "r14 aug_start")]
    out_dir = run / "analysis"
    out_dir.mkdir(exist_ok=True)
    T.to_csv(out_dir / "trees.csv", index=False)
    plain = T[T["group"] == "r12 plain"].set_index("building")
    for c in ["rmse_24h", "rmse_1h", *PHYS]:
        T[f"r_{c}"] = T[c] / T["building"].map(plain[c])
    order = ["r12 plain", "r14 aug_moves", "r14 aug_start", *sorted(own)]
    order = [o for o in order if o in set(T["group"])]
    g = T.groupby("group")
    cols = [f"rmse_{lab}" for lab in H.values()]
    t1 = pd.DataFrame(
        {
            "n": g.size(),
            **{c: g[c].median() for c in cols},
            "/plain 1h": g["r_rmse_1h"].median(),
            "/plain 24h": g["r_rmse_24h"].median(),
        }
    ).loc[order]
    t2 = pd.DataFrame(
        {
            "struct_steps": g["struct_steps"].mean(),
            "aug_steps": g["aug_steps"].mean(),
            "hidden": g["hidden"].mean(),
            **{c: g[c].median() for c in PHYS},
            **{f"/plain {c}": g[f"r_{c}"].median() for c in PHYS},
        }
    ).loc[order]
    n_done = T["group"].isin(own).sum()
    out = [
        f"# Run 17 B: restricted augmentation in the search ({run.name})\n",
        f"{n_done} constrained / prior trees done; references on the same buildings: run 14 "
        f"({run14.name}) and run-12 plain trees ({run12.name}). Medians; /plain = median "
        "per-building ratio to the run-12 plain tree. Compare groups on the buildings "
        "they share (partial runs: n differs).\n",
        f"\n## Test RMSE [K]\n\n{md(t1)}\n",
        f"\n## Structure and physicality\n\n"
        f"Steps and hidden: means; UA W/K, C_hid kWh/K, tau_max h.\n\n{md(t2)}\n",
        "\n## Elements of the constrained trees\n\n"
        + md(
            T[T["group"].isin(own)].set_index("building")[
                ["group", "elements", "struct_steps", "hidden", "UA_env", "UA_tot"]
            ]
        )
        + "\n",
    ]
    (out_dir / "tables.md").write_text("\n".join(out))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for a, c, lab in zip(
        ax,
        ["r_rmse_24h", "r_UA_env", "r_C_hid"],
        ["24 h RMSE / plain", "UA_env / plain", "C_hid / plain"],
        strict=True,
    ):
        data = [T.loc[T["group"] == o, c].replace([np.inf, 0], np.nan).dropna() for o in order]
        a.boxplot(data, vert=False, tick_labels=order)
        a.axvline(1, color="k", lw=0.8)
        a.set_xscale("log")
        a.set_xlabel(lab)
    fig.tight_layout()
    fig.savefig(out_dir / "search_ratios.png", dpi=130)
    print(f"wrote {out_dir / 'tables.md'}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    if sys.argv[1] == "--fixed":
        fixed_report(Path(sys.argv[2]))
    else:
        search_report(*map(Path, sys.argv[2:5]))
