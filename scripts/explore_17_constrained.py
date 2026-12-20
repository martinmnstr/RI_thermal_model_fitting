# %% [markdown]
# Run A of notes/21_constrained_augment.md: augmentation elements restricted to what the
# RC physics cannot express, on fixed structures (the plain run-12 final trees,
# trees/*fin_[abcd]*.json, of the buildings in configs/17_augtree_constrained.yaml
# `fixed`). Fit settings and test windows as explore_12_augment.py (kstep_w, chunk 672,
# warmup 192, stride 8, max_iter 200, wide bounds; init = tree params + element
# defaults). Variants: see VARIANTS (restriction: condp = peak-only conductance, frozen
# = physical C, R, Aw kept at the plain tree values, l2 = element magnitude penalty).
# Resume-safe: one JSON per building and variant in <run>/cache.
# Run:    python scripts/explore_17_constrained.py configs/17_augtree_constrained.yaml [<run>]
# Report: python scripts/analyse_17_constrained.py --fixed <run>

# %%
import json
import multiprocessing as mp
import re
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import explore_10_residuals as r10  # noqa: E402
import explore_12_augment as e12  # noqa: E402  (building data, element stats, scheduler bits)

from rcfit.augment import conductance  # noqa: E402
from rcfit.fit import WIDE_BOUNDS, element_free, fit_ml, loss_value  # noqa: E402
from rcfit.init import with_disturbance_defaults  # noqa: E402
from rcfit.models import network_from_dict  # noqa: E402
from rcfit.runs import load_config, make_run_dir  # noqa: E402

THREADS_START = 430  # start a fit only below this many threads of the user
# name: (disturb, augment, restriction); restriction "frozen" | "l2a" | "l2b" | ""
VARIANTS = {
    "base": ((), (), ""),
    "four_cond": ((), ("four", "cond"), ""),
    "four_condp": ((), ("four", "condp"), ""),
    "four_cond_frz": ((), ("four", "cond"), "frozen"),
    "four_cond_l2a": ((), ("four", "cond"), "l2a"),
    "four_cond_l2b": ((), ("four", "cond"), "l2b"),
    "rw_osc": (("rw", "osc"), (), ""),
    "rw_osc_frz": (("rw", "osc"), (), "frozen"),
}


def refit(tree_path: str, variant: str, l2: list[float], out: str) -> None:
    disturb, augment, restr = VARIANTS[variant]
    d = json.loads(Path(tree_path).read_text())
    net = replace(network_from_dict(d["network"]), disturb=disturb, augment=augment)
    B = e12.building(tree_path, net)
    y, u = B["y"], B["u"]
    a, b = d["train"]
    c = d["val_end"]
    init = with_disturbance_defaults(net, d["params"])
    kw = dict(r10.FIT)
    if restr == "frozen":
        kw["free"] = element_free(net)
    elif restr in ("l2a", "l2b"):
        kw["l2_elements"] = l2[restr == "l2b"]
    t0 = time.time()
    res = fit_ml(net, y[a:b], u[a:b], init, dt=r10.DT, bounds=WIDE_BOUNDS, **kw)
    secs = time.time() - t0
    tests = {k: tuple(v) for k, v in d["test_windows"].items()}
    val = loss_value(net, res.params, y[b - r10.W : c], u[b - r10.W : c], r10.DT, "kstep_w", r10.W)
    elements = e12.element_stats(net, res.params, B)
    if net.zones_of("condp"):  # element_stats knows cond only
        hour = B["hour"][a:b]
        H = conductance(net, res.params, hour, "condp")
        for k, i in enumerate(net.zones_of("condp")):
            flow = H[:, k] * (u[a:b, 0] - y[a:b, i])
            elements[i]["condp_kW"] = float(np.sqrt(np.nanmean(flow**2)))
            elements[i]["condp_H_mean_W_K"] = float(1000 * H[:, k].mean())
    rec = {"building": e12.stem(tree_path), "variant": variant, "tree": tree_path,
           "vent": int(re.search(r"vent(\d)", d["path"]).group(1)), "seconds": secs,
           "n_iter": res.n_iter, "converged": res.converged, "at_bound": res.at_bound,
           "network": {"disturb": disturb, "augment": augment}, "restriction": restr,
           "l2_elements": kw.get("l2_elements", 0.0), "train_loss": res.loss,
           "val_loss": val, "params": res.params, "plain_params": d["params"],
           "scores": r10.window_scores(net, res.params, y, u, tests),
           "elements": elements}  # fmt: skip
    e12.write_json(out, rec)


def run_job(job: tuple) -> None:
    torch.set_num_threads(1)
    try:
        refit(*job)
    except Exception:
        e12.write_json(job[-1], {"error": traceback.format_exc(), "job": list(job)})


def trees(run12: Path, buildings: list[str]) -> list[str]:
    out = []
    for bld in buildings:
        hits = sorted((run12 / "trees").glob(f"B_fin_[abcd]_*_{bld}.json"))
        assert len(hits) == 1, (bld, hits)
        out.append(str(hits[0]))
    return out


def main() -> None:
    cfg = load_config(sys.argv[1])
    fx = cfg["fixed"]
    if len(sys.argv) > 2:
        run = Path(sys.argv[2])
    else:
        run = make_run_dir({**cfg, "name": "17_constrained_fixed"})
    cache = run / "cache"
    cache.mkdir(exist_ok=True)
    jobs = [
        (t, v, fx["l2_elements"], str(cache / f"{e12.stem(t)}__{v}.json"))
        for v in VARIANTS
        for t in trees(Path(fx["run12"]), fx["buildings"])
    ]
    pending = [j for j in jobs if not Path(j[-1]).exists()]
    print(f"{run}: {len(pending)} of {len(jobs)} fits to do", flush=True)
    ctx = mp.get_context("spawn")
    running: list = []
    while pending or running:
        running = [p for p in running if p.is_alive()]
        if pending and len(running) < fx["max_procs"] and e12.user_threads() < THREADS_START:
            p = ctx.Process(target=run_job, args=(pending.pop(0),))
            p.start()
            running.append(p)
            time.sleep(2)
        else:
            time.sleep(5)
    (run / "done.txt").write_text(time.strftime("%Y-%m-%d %H:%M") + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
