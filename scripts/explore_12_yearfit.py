# %% [markdown]
# Season dependence of the final structures (generalises explore_10_seasons.py to any run
# and group): for each finished tree keep its structure and refit the parameters on 4 weeks
# starting in winter, spring, summer or autumn (doy 15, 105, 196, 316) and on the whole first
# year with the four test windows masked (NaN); score every fit (and the tree's own params)
# on all four season test windows (train-season x test-season).
# Resume-safe: one JSON per tree in fits/, existing ones are skipped.
# Run: uv run python scripts/explore_12_yearfit.py runs/<date>_12_final 'fin_*' 30
# Writes <run>/analysis/yearfit/{fits/<tree>.json, scores.csv, fits.csv, tables.md,
# season_matrix.png}.

# %%
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

from rcfit.data import parse_case
from rcfit.experiment import STEPS_DAY, building_data, first_index, score
from rcfit.fit import fit_ml
from rcfit.models import network_from_dict
from rcfit.runs import load_config

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEASONS = {"winter": 15, "spring": 105, "summer": 196, "autumn": 316}  # train start doy
TRAIN_WEEKS = 4
YEAR = 365 * STEPS_DAY  # full-year fit: first year of the series, test windows masked
MAX_ITER = 200
HZ = {"rmse_1": "15 min", "rmse_4": "1 h", "rmse_24": "6 h", "rmse_96": "24 h"}
ORDER_FIT = ["winter", "spring", "summer", "autumn", "year", "tree"]
ORDER_TEST = list(SEASONS)


def md(df: pd.DataFrame, fmt: str = "{:.3g}") -> str:
    head = ["", *map(str, df.columns)]
    rows = [[str(i), *(fmt.format(v) if isinstance(v, float) else str(v) for v in x)]
            for i, x in zip(df.index, df.to_numpy(), strict=True)]  # fmt: skip
    return "\n".join("| " + " | ".join(x) + " |" for x in [head, ["---"] * len(head), *rows])


# %% one tree
def windows(doy: np.ndarray, sp: dict) -> dict[str, dict]:
    """Per season: train (a, b) and test (start incl. warm-up, end), split as in the runs."""
    w = sp["warmup_days"] * STEPS_DAY
    out = {}
    for s, d in SEASONS.items():
        a = first_index(doy, d)
        b = a + TRAIN_WEEKS * 7 * STEPS_DAY
        c = b + sp["val_weeks"] * 7 * STEPS_DAY
        out[s] = {"train": (a, b), "test": (c - w, c + sp["test_weeks"] * 7 * STEPS_DAY)}
    return out


def run_tree(tree_path: str, cfg: dict, out_path: str) -> dict:
    """Refit one tree's final structure on the 4 seasons and the masked year, score all."""
    torch.set_num_threads(1)
    d = json.loads(Path(tree_path).read_text())
    net = network_from_dict(d["network"])
    y, u, _, doy = building_data(d["path"], "rooms")
    sp = cfg["B"]["split"]
    win = windows(doy, sp)
    w, dt, hz = sp["warmup_days"] * STEPS_DAY, cfg["dt"], cfg["horizons"]
    kw = dict(cfg["fit_kwargs"], loss=d["loss"], max_iter=MAX_ITER)
    y_year = y[:YEAR].copy()
    for v in win.values():
        s, e = v["test"]
        y_year[s : min(e, YEAR)] = np.nan
    fits = {"tree": {"params": d["params"]}}
    data = {s: (y[slice(*v["train"])], u[slice(*v["train"])]) for s, v in win.items()}
    data["year"] = (y_year, u[:YEAR])
    for name, (yy, uu) in data.items():
        t0 = time.time()
        res = fit_ml(net, yy, uu, d["params"], dt=dt, **kw)
        fits[name] = {"params": res.params, "seconds": time.time() - t0, "n_iter": res.n_iter,
                      "n_evals": res.n_evals, "converged": res.converged, "loss": res.loss,
                      "n_obs": res.n_obs, "steps": len(yy)}  # fmt: skip
    scores = []
    for fname, f in fits.items():
        for tname, v in win.items():
            s, e = v["test"]
            sc = score(net, f["params"], y[s:e], u[s:e], dt, hz, w)
            sc = {k: x for k, x in sc.items() if not k.endswith("per_zone")}
            scores.append({"fit": fname, "test": tname, **sc})
    out = {"tree": Path(tree_path).stem, "group": d.get("name"), "path": d["path"],
           **parse_case(d["path"]), "n_params": len(net.params), "describe": net.describe(),
           "tree_train": d["train"], "tree_test": d["test"], "fits": fits, "scores": scores,
           "windows": win}  # fmt: skip
    tmp = Path(out_path).with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.rename(out_path)  # atomic: a killed worker leaves no half-written result
    return out


def run_safe(args: tuple) -> tuple[str, float | None, str]:
    """Worker entry: (tree, year-fit seconds, error message)."""
    try:
        r = run_tree(*args)
        return r["tree"], r["fits"]["year"]["seconds"], ""
    except Exception:
        return Path(args[0]).stem, None, traceback.format_exc(limit=3)


# %% aggregation
def matrices(S: pd.DataFrame, col: str) -> pd.DataFrame:
    m = S.groupby(["fit", "test"])[col].median().unstack("test")
    return m.reindex(index=[f for f in ORDER_FIT if f in m.index], columns=ORDER_TEST)


def heatmaps(S: pd.DataFrame, out: Path) -> None:
    groups = [("all", S), *((f"vent{v}", S[S["vent"] == v]) for v in sorted(S["vent"].unique()))]
    cols = [("rmse_1", "15 min"), ("rmse_96", "24 h")]
    fig, axes = plt.subplots(len(cols), len(groups), figsize=(4.2 * len(groups), 7.5),
                             squeeze=False)  # fmt: skip
    for j, (gname, g) in enumerate(groups):
        for i, (col, label) in enumerate(cols):
            m = matrices(g, col)
            ax = axes[i, j]
            vmax = np.nanmax(matrices(S, col).to_numpy()) * 1.3
            ax.imshow(m.to_numpy(), cmap="Blues", vmin=0, vmax=vmax)
            for (r, c), v in np.ndenumerate(m.to_numpy()):
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=9)
            ax.set_xticks(range(m.shape[1]), m.columns, rotation=30)
            ax.set_yticks(range(m.shape[0]), m.index)
            ax.set_title(f"{gname} (n={g['tree'].nunique()}): RMSE {label} [K]", fontsize=10)
            ax.grid(False)
            if j == 0:
                ax.set_ylabel("fitted on")
            if i == len(cols) - 1:
                ax.set_xlabel("tested on")
    fig.tight_layout()
    fig.savefig(out / "season_matrix.png", dpi=110)
    plt.close(fig)


def report(run: Path, out: Path) -> None:
    res = [json.loads(p.read_text()) for p in sorted((out / "fits").glob("*.json"))]
    if not res:
        print("no fits yet")
        return
    S = pd.DataFrame([{"tree": r["tree"], "group": r["group"], "vent": r["vent"], **s}
                      for r in res for s in r["scores"]])  # fmt: skip
    F = pd.DataFrame([{"tree": r["tree"], "group": r["group"], "vent": r["vent"],
                       "n_params": r["n_params"], "fit": k,
                       **{x: v for x, v in f.items() if x != "params"}}
                      for r in res for k, f in r["fits"].items() if k != "tree"])  # fmt: skip
    F["sec_per_iter"] = F["seconds"] / F["n_iter"].clip(lower=1)
    S.to_csv(out / "scores.csv", index=False)
    F.to_csv(out / "fits.csv", index=False)
    heatmaps(S, out)
    n = S["tree"].nunique()
    lines = [f"# Season dependence of the final structures ({run.name}, {n} trees)\n",
             "Rows: training data (4 weeks from doy winter 15, spring 105, summer 196, autumn "
             "316; year = first year with the four test windows set to NaN; tree = the tree's "
             "own params, no refit). Columns: 4-week test windows after each season's 2-week "
             "validation (2-day warm-up). Median RMSE over trees [K]. Groups: "
             + ", ".join(f"{k} {v}" for k, v in S.groupby("group")["tree"].nunique().items())
             + "\n"]  # fmt: skip
    for gname, g in [
        ("all", S),
        *((f"vent {v}", S[S["vent"] == v]) for v in sorted(S["vent"].unique())),
    ]:
        for col, label in HZ.items():
            lines += [f"\n## {gname} (n={g['tree'].nunique()}), RMSE {label}\n",
                      md(matrices(g, col), "{:.3f}")]  # fmt: skip
    p = S[S["fit"] != "tree"].pivot_table(index=["tree", "test"], columns="fit", values="rmse_96")
    best = p.idxmin(axis=1).groupby(level="test").value_counts().unstack(fill_value=0)
    lines += ["\n## Best fit per tree and test season (count, RMSE 24 h)\n",
              md(best.reindex(ORDER_TEST).fillna(0).astype(int))]  # fmt: skip
    rows = {}
    for t in ORDER_TEST:
        q = p.xs(t, level="test")
        off = q[[s for s in ORDER_TEST if s != t]]
        rows[t] = {
            "year/same median": float((q["year"] / q[t]).median()),
            "year/same worst": float((q["year"] / q[t]).max()),
            "year better (n)": int((q["year"] < q[t]).sum()),
            "other-season/same median": float(off.div(q[t], axis=0).stack().median()),
            "year / best-other median": float((q["year"] / off.min(axis=1)).median()),
        }
    lines += ["\n## Year fit vs same-season fit, RMSE 24 h ratios per tree (< 1: better)\n",
              md(pd.DataFrame(rows).T)]  # fmt: skip
    spread = S[S["fit"].isin(ORDER_TEST)].groupby(["tree", "test"])["rmse_96"].agg(["min", "max"])
    lines += ["\n## Dependence on the training window: per tree and test season, max / min "
              "RMSE 24 h over the four 4-week fits (median)\n",
              md((spread["max"] / spread["min"]).groupby(level="test").median()
                 .to_frame("max/min").reindex(ORDER_TEST))]  # fmt: skip
    stalled = F[F["n_iter"] <= 2]
    lines += [f"\n## Stalled fits (<= 2 L-BFGS iterations): {len(stalled)} of {len(F)}, "
              f"in {stalled['tree'].nunique()} trees\n",
              md(stalled.groupby("fit").size().to_frame("n")) if len(stalled) else ""]  # fmt: skip
    t = F.groupby("fit")[["seconds", "n_iter", "n_evals", "sec_per_iter", "steps"]].median()
    t["converged"] = F.groupby("fit")["converged"].mean()
    lines += [
        "\n## Timing per fit (median over trees)\n",
        md(t.reindex([f for f in ORDER_FIT if f in t.index])),
        f"\nTotal fit time {F['seconds'].sum() / 3600:.1f} core-h, "
        f"{F.groupby('tree')['seconds'].sum().median() / 60:.1f} min per tree (median).",
    ]
    (out / "tables.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({n} trees)")


# %%
if __name__ == "__main__":
    run, group, n_workers = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    cfg = load_config(run / "config.yaml")
    out = run / "analysis" / "yearfit"
    (out / "fits").mkdir(parents=True, exist_ok=True)
    paths = [p for p in sorted((run / "trees").glob(f"B_{group}_*.json"))
             if json.loads(p.read_text()).get("done")]  # fmt: skip
    todo = [(str(p), cfg, str(out / "fits" / p.name)) for p in paths
            if not (out / "fits" / p.name).exists()]  # fmt: skip
    print(f"{len(paths)} finished trees in {group}, {len(todo)} to fit, {n_workers} workers",
          flush=True)  # fmt: skip
    t0 = time.time()
    if todo:
        with ProcessPoolExecutor(min(n_workers, len(todo)), get_context("spawn")) as pool:
            futs = [pool.submit(run_safe, a) for a in todo]
            for k, f in enumerate(as_completed(futs), 1):
                tree, sec, err = f.result()
                msg = f"year fit {sec:.0f} s" if err == "" else f"ERROR\n{err}"
                print(f"{time.time() - t0:7.0f} s  {k}/{len(todo)}  {tree[:70]}  {msg}",
                      flush=True)  # fmt: skip
    report(run, out)
