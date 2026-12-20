# %% [markdown]
# Pilot: season matrix for 12-week fits (notes/25c_report_verify_inputs_seasons.md, item 2).
# The fixed final structures of the 12-week plain search (run 23, group w12_plain) are refitted
# on 4 and on 12 weeks ending on the same day in each season, and every fit is scored on four
# season test windows (train season x test season). Paired per building: ratio 12w / 4w.
# Windows (absolute days of the 3-year series, 0 = 1 Jan of year 1):
#   training end E: winter 408 (year 2), spring 133, summer 224, autumn 344 (year 1), i.e. the
#   ends of the 4-week windows of explore_12_yearfit.py (start doy 15 / 105 / 196 / 316); winter
#   moves to year 2 because 12 weeks before day 43 are not in the data.
#   test: 4 weeks starting E + 14 + 365 (the "next" window of the runs: same dates one year after
#   the 2-week validation gap), 2-day warm-up: winter 787, spring 512, summer 603, autumn 723.
#   No test window overlaps any training window (latest training day 408, earliest test 510).
# Fits as explore_12_yearfit.py: kstep_w, fit_kwargs of configs/23_final_w12.yaml, max_iter 200,
# started from the tree's own parameters.
# Run: uv run --no-sync python scripts/analyse_25c_season12.py [<run dir>] [--workers 6] [--n 6]
#      --n 0: all 216 run-23 buildings (samples sA-sL; full version, notes/25c item 2)
#      --struct both: also the 4w structures of the same buildings (runs 12 / 13 fin_*), so
#      structure (4w / 12w) x refit length (4 / 12 weeks) per season (notes/25k, 2026-12-02).
#      Every fit is then also scored on the runs' own test window (22 Dec - 21 Jan, "run"),
#      except where the training window overlaps it (winter).
#      --year-only: 4w structures refitted on one year (52 weeks ending on day 408, the winter
#      training end; before every test window), train = length = "year" (notes/25k).
#      With --struct both also the 12w structures (notes/25k, owner 2026-12-02).
#      (resume-safe: one JSON per fit in <run>/fits; writes <run>/scores.csv and tables.md)

# %%
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from explore_12_yearfit import md  # noqa: E402

from rcfit.experiment import STEPS_DAY, building_data, score  # noqa: E402
from rcfit.fit import fit_ml  # noqa: E402
from rcfit.models import network_from_dict  # noqa: E402
from rcfit.runs import load_config, make_run_dir  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R23 = ROOT / "runs" / "20261022_235039_23_final_w12"
R4W = [ROOT / "runs" / "20261020_002844_12_final", ROOT / "runs" / "20261020_010857_13_full"]
CFG = ROOT / "configs" / "23_final_w12.yaml"
END = {"winter": 408, "spring": 133, "summer": 224, "autumn": 344}  # training end, day
TEST = {s: e + 14 + 365 for s, e in END.items()}  # test start, day
LENGTHS = {"4w": 4, "12w": 12, "year": 52}
WARM = 2  # days
HZ = {"rmse_1": "15min", "rmse_4": "1h", "rmse_24": "6h", "rmse_96": "24h"}


# %% one fit
def run_fit(tree: str, season: str, length: str, out: str, struct: str = "12w") -> None:
    torch.set_num_threads(1)
    cfg = load_config(CFG)
    d = json.loads(Path(tree).read_text())
    net = network_from_dict(d["network"])
    y, u, _, _ = building_data(d["path"], "rooms")
    b = END.get(season, END["winter"]) * STEPS_DAY  # year: ends with the winter window
    a = b - LENGTHS[length] * 7 * STEPS_DAY
    kw = dict(cfg["fit_kwargs"], loss=d["loss"], max_iter=200)
    t0 = time.time()
    res = fit_ml(net, y[a:b], u[a:b], d["params"], dt=cfg["dt"], **kw)
    sec = time.time() - t0
    rows = []
    w = WARM * STEPS_DAY
    wins = {ts: (day * STEPS_DAY - w, (day + 28) * STEPS_DAY) for ts, day in TEST.items()}
    rs, re_ = d["test_windows"]["test"]  # the runs' test window, incl. warm-up
    if b <= rs or a >= re_:  # no overlap with the training window
        wins["run"] = (rs, re_)
    for ts, (s, e) in wins.items():
        sc = score(net, res.params, y[s:e], u[s:e], cfg["dt"], cfg["horizons"], w)
        rows.append({"test": ts, "kstep_w": sc["loss_kstep_w"],
                     **{HZ[k]: sc[k] for k in HZ}})  # fmt: skip
    rec = {"tree": Path(tree).stem, "building": Path(d["path"]).stem, "vent": d["vent"]
           if "vent" in d else int(Path(d["path"]).stem.split("_vent")[1][0]),
           "train": season, "length": length, "struct": struct, "seconds": sec,
           "n_iter": res.n_iter,
           "train_window": [a, b], "scores": rows}  # fmt: skip
    Path(out).write_text(json.dumps(rec))


def run_safe(args: tuple) -> str:
    try:
        run_fit(*args)
        return f"ok {Path(args[-1]).name}"
    except Exception:
        Path(args[-1]).with_suffix(".err").write_text(traceback.format_exc())
        return f"ERROR {Path(args[-1]).name}"


# %% jobs: n buildings per ventilation type of sample sA (n = 0: all 216 buildings)
def tree_4w(b: str) -> Path:
    """The 4w tree of a building (run 12 first, as analyse_23_final)."""
    return next(f for r in R4W for f in sorted((r / "trees").glob(f"B_fin_*_{b}.json")))


def pick(n: int) -> list[Path]:
    t = pd.read_csv(ROOT / "runs" / "23_final" / "trees.csv")
    t = t[t["group"] == "12w"]
    if n == 0:
        return [R23 / "trees" / f"B_w12_plain_kstep_w_{b}.json" for b in t["building"]]
    t = t[t["sample"] == "sA"].sort_values(["vent", "age", "mass"])
    names = [b for _, g in t.groupby("vent") for b in g["building"].head(n)]
    return [R23 / "trees" / f"B_w12_plain_kstep_w_{b}.json" for b in names]


def report(run: Path) -> None:
    recs = [json.loads(f.read_text()) for f in sorted((run / "fits").glob("*.json"))]
    S = pd.DataFrame(
        [
            {
                k: r.get(k, "12w")
                for k in ("building", "vent", "train", "length", "struct", "seconds")
            }
            | s
            for r in recs
            for s in r["scores"]
        ]  # fmt: skip
    )
    S.to_csv(run / "scores.csv", index=False)
    if S["struct"].nunique() > 1:  # structure x length run: analysed in analyse_25k_season.py
        print(f"wrote {run / 'scores.csv'}")
        return
    S = S[S["test"] != "run"]
    order = list(END)
    lines = [f"# Season matrix for 4- and 12-week fits ({S['building'].nunique()} buildings)\n",
             "Fixed w12_plain structures of run 23; rows: training season, columns: test season "
             "(test windows one year after the training season's validation gap). Medians over "
             "buildings.\n"]  # fmt: skip
    for m in ("24h", "kstep_w", "15min"):
        for v in (None, 0, 1):
            g = S if v is None else S[S["vent"] == v]
            lab = "all" if v is None else f"vent {v}"
            for ln in LENGTHS:
                t = g[g["length"] == ln].pivot_table(m, "train", "test", "median")
                lines += [f"\n## {m}, {ln}, {lab}\n", md(t.loc[order, order])]
            p = g.pivot_table(m, ["building", "train", "test"], "length")
            r = (p["12w"] / p["4w"]).rename("r").reset_index()
            t = r.pivot_table("r", "train", "test", "median")
            lines += [f"\n## {m}, ratio 12w / 4w (median of per-building ratios), {lab}\n",
                      md(t.loc[order, order])]  # fmt: skip
            if m == "24h":
                dg = r[r["train"] == r["test"]]["r"]
                off = r[r["train"] != r["test"]]["r"]
                lines.append(
                    f"\ndiagonal median {dg.median():.3f} (improved {(dg < 1).mean():.2f}), "
                    f"off-diagonal {off.median():.3f} (improved {(off < 1).mean():.2f})"
                )
    sec = S.drop_duplicates(["building", "train", "length"]).groupby("length")["seconds"]
    lines += ["\n## Fit time (s, median / sum)\n", md(sec.agg(["median", "sum"]).round(0))]
    (run / "tables.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {run / 'tables.md'}")


# %%
def main() -> None:
    argv = sys.argv[1:]
    workers = int(argv[argv.index("--workers") + 1]) if "--workers" in argv else 6
    n = int(argv[argv.index("--n") + 1]) if "--n" in argv else 6
    args = [a for i, a in enumerate(argv) if not a.startswith("--")
            and (i == 0 or not argv[i - 1].startswith("--"))]  # fmt: skip
    both = "--struct" in argv and argv[argv.index("--struct") + 1] == "both"
    name = "25k_season_struct" if both else "25c_season12" if n else "25g_season12_full"
    run = Path(args[0]) if args else make_run_dir({"name": name, "n_per_vent": n, "both": both,
                                                   "end_day": END, "test_day": TEST})  # fmt: skip
    (run / "fits").mkdir(exist_ok=True)
    jobs = []
    if "--year-only" in argv:
        for tree in pick(n):
            trees = {"4w": tree_4w(tree.stem.removeprefix("B_w12_plain_kstep_w_"))}
            if both:  # the 12w structures as well (owner 2026-12-02)
                trees["12w"] = tree
            for st, tr in trees.items():
                out = run / "fits" / f"{st}__{tr.stem}__year__year.json"
                if not out.exists():
                    jobs.append((str(tr), "year", "year", str(out), st))
    for tree in pick(n) if "--year-only" not in argv else []:
        trees = {"12w": tree}
        if both:
            trees["4w"] = tree_4w(tree.stem.removeprefix("B_w12_plain_kstep_w_"))
        for st, tr in trees.items():
            for s in END:
                for ln in LENGTHS:
                    stem = f"{st}__{tr.stem}" if both else tr.stem
                    out = run / "fits" / f"{stem}__{s}__{ln}.json"
                    if not out.exists():
                        jobs.append((str(tr), s, ln, str(out), st))
    jobs.sort(key=lambda j: j[2] != "12w")  # long fits first
    print(f"{run}: {len(jobs)} fits, {workers} workers", flush=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        for f in as_completed([ex.submit(run_safe, j) for j in jobs]):
            print(f.result(), flush=True)
    report(run)


if __name__ == "__main__":
    main()
