# %% [markdown]
# Report of scripts/explore_22_ideas.py: accuracy of the new elements and the oracle ladder
# against the plain refit and the earlier variants of the same 12 buildings (caches of
# explore_12_augment.py and explore_17_constrained.py). Paired per-building ratios of the
# test RMSE (mean over the windows test / late / next), medians over buildings.
# Run: python scripts/analyse_22_ideas.py runs/<date>_22_ideas
# Writes <run>/analysis/{tables.md, results.csv, ratio_by_horizon.png}.

# %%
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from explore_10_residuals import HORIZONS, LAB, md  # noqa: E402

RUN12 = Path("runs/20261020_002844_12_final/analysis/augment/cache")
RUN17 = Path("runs/20261021_024448_17_constrained_fixed/cache")
REF = ["base", "four", "cond", "four_cond", "rw_osc", "rw_osc_cond", "four_condp", "four_cond_frz"]
NEW = ["xw_sol", "xw_inf", "xw_all", "pg", "pg_xw", "pg_xw_fc", "ig", "ig_four", "ig_fc",
       "ig_sol_fc", "ig_all_fc", "o_win", "o_winp", "o_ihs", "o_ihsp", "o_both", "o_bothp"]  # fmt: skip
RC = [f"rmse_{h}" for h in HORIZONS]


def load(run: Path) -> pd.DataFrame:
    rows = []
    for src, d in (("e12", RUN12), ("e17", RUN17), ("ideas", run / "cache")):
        for f in sorted(d.glob("*.json")):
            if "ridge" in f.name:
                continue
            x = json.loads(f.read_text())
            if "error" in x:
                continue
            for win, sc in x["scores"].items():
                rows.append({"src": src, "building": x["building"], "variant": x["variant"],
                             "vent": x["vent"], "window": win, "val_loss": x["val_loss"],
                             "seconds": x["seconds"], "n_iter": x["n_iter"],
                             "n_params": len(x["params"]),
                             **{f"rmse_{h}": sc[str(h)] for h in HORIZONS}})  # fmt: skip
    R = pd.DataFrame(rows)
    ideas_b = set(R[R["src"] == "ideas"]["building"])
    R = R[R["building"].isin(ideas_b)]
    # e12 / e17 fits of the same variant name: keep e12, e17 only for the names e12 lacks
    names12 = set(R[R["src"] == "e12"]["variant"])
    return R[(R["src"] != "e17") | ~R["variant"].isin(names12)].drop(columns="src")


def report(run: Path) -> None:
    R = load(run)
    out = run / "analysis"
    out.mkdir(exist_ok=True)
    R.to_csv(out / "results.csv", index=False)
    per_b = R.groupby(["vent", "variant", "building"])[
        [*RC, "val_loss", "seconds", "n_params"]
    ].mean()
    base = per_b.xs("base", level="variant")
    rel = per_b.reset_index().merge(
        base.reset_index(), on=["vent", "building"], suffixes=("", "_b")
    )
    for c in RC:
        rel[c] = rel[c] / rel[c + "_b"]
    g = rel.groupby(["vent", "variant"])
    ratio = g[RC].median().rename(columns=lambda c: LAB[int(c[5:])])
    ratio.insert(0, "n", g["building"].nunique())
    ratio["better24"] = g["rmse_96"].agg(lambda s: float((s < 1).mean()))
    ratio["val_ratio"] = g["val_loss"].median() / g["val_loss_b"].median()
    ratio["sec/base"] = g["seconds"].median() / g["seconds_b"].median()
    ratio["n_params"] = g["n_params"].median()
    order = [*REF, *NEW]
    key = ratio.index.get_level_values("variant").map(
        lambda v: order.index(v) if v in order else 99
    )
    ratio = ratio.iloc[np.lexsort([key, ratio.index.get_level_values("vent")])]
    absolute = (
        per_b.groupby(["vent", "variant"])[RC].median().rename(columns=lambda c: LAB[int(c[5:])])
    )
    absolute = absolute.iloc[np.lexsort([absolute.index.get_level_values("variant").map(
        lambda v: order.index(v) if v in order else 99), absolute.index.get_level_values("vent")])]  # fmt: skip
    md_ = [f"# New augmentation ideas, run {run.name} (scripts/explore_22_ideas.py)\n",
           "12 buildings, fixed run-12 structures, kstep_w refits (settings of explore_12 / 17). "
           "Ratios: test RMSE of the variant / plain refit, per building (mean over windows "
           "test, late, next), median over buildings; vent 0 natural, 1 mechanical. "
           "o_* = oracle signals as inputs (not available in a real building); *p = their mean "
           "hour-of-day profile.\n",
           f"\n## Median ratio to the plain refit\n\n{md(ratio)}\n",
           f"\n## Median RMSE [K]\n\n{md(absolute)}\n"]  # fmt: skip
    (out / "tables.md").write_text("\n".join(md_))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, v in zip(axes, (0, 1), strict=True):
        sub = ratio.loc[v] if v in ratio.index.get_level_values(0) else None
        if sub is None:
            continue
        for var in [o for o in order if o in sub.index]:
            ax.plot(list(LAB.values()), sub.loc[var, list(LAB.values())].to_numpy(float), marker="o",
                    label=var, ls="--" if var.startswith("o_") else "-")  # fmt: skip
        ax.axhline(1, color="k", lw=0.5)
        ax.set_title(f"vent {v}: RMSE / plain refit")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "ratio_by_horizon.png", dpi=120)
    print("\n".join(md_))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
