# %% [markdown]
# Overnight run 1 (notes/06_overnight.md): Block A (fitting method at scale), B (structure
# searches, every candidate logged), C (learning curve + full year). One JSON per job in
# <run>/jobs/, search trees saved after every step in <run>/trees/. Resumable: pass the
# run dir as second argument to skip finished jobs.
# Start (threads capped first; see notes/00_roadmap.md):
#   export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
#   set -a; source .env; set +a
#   nohup uv run python scripts/run_06_overnight.py configs/06_overnight.yaml \
#       > runs/06_overnight.log 2>&1 &

# %%
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from rcfit.augment import hour_of_day
from rcfit.data import parse_case
from rcfit.discover import SearchConfig, discover, initial_network, search_inputs, select_inputs
from rcfit.experiment import (
    STEPS_DAY,
    building_data,
    describe_fit,
    first_index,
    pick_per_cell,
    real_buildings,
    score,
    sim_cases,
)  # fmt: skip
from rcfit.fit import fit_ml, ua_reference
from rcfit.init import signature_init
from rcfit.models import Network, network_from_dict, parse_network
from rcfit.runs import load_config, make_run_dir, safe_workers


def network_for(spec: dict, n_rooms: int) -> Network:
    if spec["zones"] == "house":
        return parse_network(1, spec["edges"], spec["solar"], spec.get("heat"))
    return initial_network(n_rooms, spec["start"])


def _json(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


# %% job types
def fit_job(job: dict) -> dict:
    """Block A / C: one model, one loss, one building, one training window."""
    cfg = job["cfg"]
    spec = cfg["models"][job["model"]]
    y, u, names, doy = building_data(job["path"], spec["zones"])
    net = network_for(spec, y.shape[1])
    dt, w = cfg["dt"], job["warmup_days"] * STEPS_DAY
    a, b = job["train"]
    init, sig = signature_init(net, y[a:b], u[a:b], dt)
    res = fit_ml(net, y[a:b], u[a:b], init, dt=dt, **dict(cfg["fit_kwargs"], loss=job["loss"]))
    row = {
        "zones": len(names), "n_params": res.n_params, "seconds": res.seconds,
        "n_evals": res.n_evals, "converged": res.converged, "train_loss": res.loss,
        "train_nll_per_obs": res.nll / res.n_obs, "at_bound": " ".join(res.at_bound),
        "sig_UA": float(np.mean([s["UA"] for s in sig])), "params": res.params,
        **describe_fit(net, res.params),
    }  # fmt: skip
    for tname, (s, e) in job["tests"].items():
        if e <= len(y):
            for k, v in score(net, res.params, y[s:e], u[s:e], dt, cfg["horizons"], w).items():
                row[f"{tname}_{k}"] = v
    return row


def test_windows(job: dict, sp: dict, n: int) -> dict[str, tuple[int, int]]:
    """Test periods (start incl. warm-up, end): directly after validation; optionally a
    later one in the same season (`late_gap_weeks` after the first) and the same dates one
    year later (`next_season`, sims only). Windows beyond the data are left out."""
    w, c = sp["warmup_days"] * STEPS_DAY, job["val_end"]
    e = c + sp["test_weeks"] * 7 * STEPS_DAY
    out = {"test": (c - w, e)}
    if sp.get("late_gap_weeks"):
        s = e + sp["late_gap_weeks"] * 7 * STEPS_DAY
        out["late"] = (s - w, s + sp["test_weeks"] * 7 * STEPS_DAY)
    if sp.get("next_season") and "wetReal" not in job["path"]:
        out["next"] = (c - w + 365 * STEPS_DAY, e + 365 * STEPS_DAY)
    return {k: v for k, v in out.items() if v[1] <= n}


def tree_job(job: dict) -> dict:
    """Block B: one structure search, saved after every step. Per-tree overrides from the
    config's tree entry: `search` (SearchConfig fields), `split`, `candidate_max_iter`."""
    cfg, bcfg = job["cfg"], job["cfg"]["B"]
    sp = {**bcfg["split"], **job.get("split", {})}
    y, u, names, doy = building_data(job["path"], "rooms")
    a, b, c = job["train"][0], job["train"][1], job["val_end"]
    w = sp["warmup_days"] * STEPS_DAY
    var = bcfg["variants"][job["variant"]]
    search = {**bcfg["search"], **job.get("search", {})}
    for k in ("exclude_moves", "phys_prune_at", "aug_moves", "aug_start"):  # lists -> tuples
        if k in search:
            search[k] = tuple(search[k])
    cols: tuple[str, ...] = ()  # u columns incl. augment inputs of every room (rcfit.discover)
    kinds = (*search.get("aug_moves", ()), *search.get("aug_start", ()))
    if kinds:
        hour = hour_of_day(doy, cfg["dt"])
        u, cols = search_inputs(y.shape[1], kinds, y, u, hour, ref=slice(a, b))
    max_iter = job.get("candidate_max_iter", bcfg["candidate_max_iter"])
    fit_kw = {**cfg["fit_kwargs"], **job.get("fit_kwargs", {})}  # per-tree override (notes/22)
    if lam := fit_kw.pop("ua_prior_lam", 0.0):  # energy-balance prior on UA (notes/22)
        day = np.cumsum(np.diff(doy[a:b], prepend=doy[a]) != 0)
        fit_kw["ua_prior"] = (ua_reference(y[a:b], u[a:b], day), lam)
    scfg = SearchConfig(
        dt=cfg["dt"], criterion=job["criterion"], start=var["start"], phases=tuple(var["phases"]),
        val_warmup=w, n_workers=1, inputs=cols,
        fit_kwargs=dict(fit_kw, loss=job["loss"], max_iter=max_iter), **search,
    )  # fmt: skip
    out_path = Path(job["out"])
    tests = test_windows(job, sp, len(y))
    path_tests: dict[str, dict] = {}  # test error of each model on the path (analysis only)

    def evaluate(params: dict, network: dict) -> dict:
        net = network_from_dict(network)
        un = select_inputs(net, u, cols)
        return {name: score(net, params, y[s:e], un[s:e], cfg["dt"], cfg["horizons"], w)
                for name, (s, e) in tests.items()}  # fmt: skip

    def save(partial: dict, done: bool = False) -> None:
        if "start" not in path_tests and "start" in partial:  # the first fitted model
            st = partial["start"]
            path_tests["start"] = {"describe": network_from_dict(st["network"]).describe(),
                                   **evaluate(st["params"], st["network"])["test"]}  # fmt: skip
        key = str(len(partial["steps"]))
        if not done and key not in path_tests:
            sc = evaluate(partial["params"], partial["network"])["test"]
            path_tests[key] = {"describe": partial["describe"], **sc}
        out_path.write_text(json.dumps({**job_meta(job), "rooms": names, "done": done,
                                        "test_windows": tests, "path_tests": path_tests,
                                        **partial}, default=_json))  # fmt: skip

    t0 = time.time()
    res = discover(y[a:b], u[a:b], y[b - w : c], u[b - w : c], scfg, log=lambda *_: None,
                   on_step=save)  # fmt: skip
    net = network_from_dict(res["network"])
    scores = evaluate(res["params"], res["network"])
    test = scores["test"]
    res["test"] = test
    for name, sc in scores.items():
        if name != "test":
            res[f"test_{name}"] = sc
    res["final"] = describe_fit(net, res["params"])
    res["seconds_total"] = time.time() - t0
    save(res, done=True)
    return {"tree": str(out_path), "n_steps": len(res["steps"]), "describe": res["describe"],
            "test_rmse_96": test["rmse_96"], "seconds": res["seconds_total"]}  # fmt: skip


def job_meta(job: dict) -> dict:
    return {k: v for k, v in job.items() if k not in ("cfg", "out")}


def run(job: dict) -> dict:
    t0 = time.time()
    out = {**job_meta(job), **parse_case(job["path"])}
    try:
        out.update(tree_job(job) if job["kind"] == "tree" else fit_job(job))
    except Exception:  # noqa: BLE001 - one failed job must not stop the night
        out["error"] = traceback.format_exc(limit=4)
    out["wall_seconds"] = time.time() - t0
    Path(job["out_job"]).write_text(json.dumps(out, default=_json))
    return out


# %% job lists
def select_buildings(cfg: dict) -> dict[str, list[str]]:
    cases = sim_cases()
    A = cfg["A"]["buildings"] if "A" in cfg else None
    sel = {}
    if "A" in cfg:
        sel["A"] = pick_per_cell(cases, A["per"], A["n"], A["seed"]) + (
            real_buildings() if A["real"] else [])  # fmt: skip
    # named building sets: file-name stems (Use ids repeat across buildings)
    paths = {Path(p).stem: p for p in [*cases["path"], *real_buildings()]}
    for name, stems in cfg["B"].get("sets", {}).items():
        sel[name] = [paths[st] for st in stems]
    # sampled sets, in config order: n per cell of `per` (seeded), optionally from another
    # set, filtered by case parameters, excluding other sets, and `take` of them at random
    for name, sp in cfg["B"].get("samples", {}).items():
        pool = cases[cases["path"].isin(sel[sp["from"]])] if "from" in sp else cases
        for k, v in sp.get("filter", {}).items():
            pool = pool[pool[k] == str(v)]
        excl = {p for s in sp.get("exclude", []) for p in sel[s]}
        picked = (pick_per_cell(pool, sp["per"], sp.get("n", 1), sp["seed"], exclude=excl)
                  if "per" in sp else [p for p in pool["path"] if p not in excl])  # fmt: skip
        if "take" in sp:
            rng = np.random.default_rng(sp["seed"])
            picked = list(rng.choice(picked, min(sp["take"], len(picked)), replace=False))
        sel[name] = picked
        if "chunk" in sp:  # also as <name>_01, <name>_02, ... of `chunk` buildings each
            for i in range(0, len(picked), sp["chunk"]):
                sel[f"{name}_{i // sp['chunk'] + 1:02d}"] = picked[i : i + sp["chunk"]]
    if "core" not in cfg["B"]:
        return sel
    core = cfg["B"]["core"]
    cand = pick_per_cell(cases, core["per"], core["n"], core["seed"])
    rng = np.random.default_rng(core["seed"])
    sel["core"] = list(rng.choice(cand, core["n_sims"], replace=False)) + (
        real_buildings() if core["real"] else [])  # fmt: skip
    ex = cfg["B"]["extra"]
    cand = pick_per_cell(cases, ex["per"], ex["n"], ex["seed"], exclude=set(sel["core"]))
    sel["extra"] = list(np.random.default_rng(ex["seed"]).choice(cand, ex["n_sims"], replace=False))
    if "C" not in cfg:
        return sel
    C = cfg["C"]["buildings"]
    cand = pick_per_cell(cases, C["per"], C["n"], C["seed"])
    rest = cases[~cases["path"].isin(cand)]["path"].to_numpy()
    sel["C"] = cand + list(
        np.random.default_rng(C["seed"]).choice(rest, C["extra_random"], replace=False)
    )
    return sel


def make_jobs(cfg: dict, sel: dict, run_dir: Path) -> list[dict]:
    jobs = []
    # B trees first (longest)
    for t in cfg["B"]["trees"]:
        sp = {**cfg["B"]["split"], **t.get("split", {})}  # per-tree override, e.g. 4 weeks
        for p in sel[t["buildings"]]:
            _, _, _, doy = building_data(p, "house")
            a = first_index(doy, sp["train_start_doy"])
            b = a + sp["train_weeks"] * 7 * STEPS_DAY
            jid = f"B_{t.get('name', t['variant'])}_{t['loss']}_{Path(p).stem}"
            jobs.append({"kind": "tree", "block": "B", "id": jid, "path": p, **t, "train": (a, b),
                         "val_end": b + sp["val_weeks"] * 7 * STEPS_DAY,
                         "out": str(run_dir / "trees" / f"{jid}.json")})  # fmt: skip
    # A
    sp = cfg["A"]["split"] if "A" in cfg else None
    for p in sel.get("A", []):
        _, _, _, doy = building_data(p, "house")
        a = first_index(doy, sp["train_start_doy"])
        b = a + sp["train_weeks"] * 7 * STEPS_DAY
        c = b + sp["test_weeks"] * 7 * STEPS_DAY
        w = sp["warmup_days"] * STEPS_DAY
        tests = {"test": (b - w, c)}
        if sp["next_season"] and "wetReal" not in p:
            off = 365 * STEPS_DAY
            tests["next"] = (b - w + off, c + off)
        for m in cfg["A"]["models"]:
            for loss in cfg["A"]["losses"]:
                jid = f"A_{m}_{loss}_{Path(p).stem}"
                jobs.append({"kind": "fit", "block": "A", "id": jid, "path": p, "model": m,
                             "loss": loss, "train": (a, b), "tests": tests,
                             "warmup_days": sp["warmup_days"]})  # fmt: skip
    # C
    sp = cfg["C"]["split"] if "C" in cfg else None
    for p in sel.get("C", []):
        _, _, _, doy = building_data(p, "house")
        s = first_index(doy, sp["test_start_doy"], after=first_index(doy, 288))
        e = s + sp["test_weeks"] * 7 * STEPS_DAY
        w = sp["warmup_days"] * STEPS_DAY
        for m in cfg["C"]["models"]:
            for loss in cfg["C"]["losses"]:
                for wk in cfg["C"]["train_weeks"]:
                    jid = f"C_{m}_{loss}_{wk}w_{Path(p).stem}"
                    jobs.append({"kind": "fit", "block": "C", "id": jid, "path": p, "model": m,
                                 "loss": loss, "train_weeks": wk,
                                 "train": (max(s - wk * 7 * STEPS_DAY, 0), s),
                                 "tests": {"test": (s - w, e)},
                                 "warmup_days": sp["warmup_days"]})  # fmt: skip
    jobs = [j for j in jobs if j["block"] in cfg.get("blocks", "ABC")]  # e.g. trees only
    for j in jobs:
        j["cfg"] = cfg
        j["out_job"] = str(run_dir / "jobs" / f"{j['id']}.json")
    return jobs


# %% file-based scheduling: independent workers claim jobs (no central pool to hang)
def claim_path(run_dir: Path, jid: str) -> Path:
    return run_dir / "claims" / f"{jid}.claim"


def max_workers(run_dir: Path) -> int | None:
    """Worker cap from <run_dir>/max_workers (written by scripts/governor.sh), if any."""
    try:
        return int((run_dir / "max_workers").read_text())
    except (OSError, ValueError):
        return None


def live_workers(run_dir: Path) -> int:
    """Worker processes of this run, across all launchers."""
    r = subprocess.run(
        ["pgrep", "-fc", "--", f"--worker {run_dir} "], capture_output=True, text=True
    )
    return int(r.stdout.strip() or 0)


def worker(run_dir: Path, index: int, tree_slots: int, deadline: float) -> None:
    """Take the next free job in priority order, run it, repeat. Workers with
    index >= tree_slots skip search trees, so Blocks A and C always progress. A worker
    with index >= the cap in <run_dir>/max_workers exits before claiming a new job."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = load_config(run_dir / "config.yaml")
    on_gpu = cfg["B"].get("search", {}).get("device") == "cuda"
    if on_gpu and torch.cuda.device_count() > 1:  # batched trees: spread GPUs
        torch.cuda.set_device(index % torch.cuda.device_count())
    jobs = json.loads((run_dir / "jobs.json").read_text())
    while time.time() < deadline:
        cap = max_workers(run_dir)
        if cap is not None and index >= cap:
            print(f"worker {index}: max_workers {cap}, exiting", flush=True)
            return
        for job in jobs:
            if job["kind"] == "tree" and index >= tree_slots:
                continue
            if Path(job["out_job"]).exists():
                continue
            try:  # atomic claim: only one worker can create the file
                fd = os.open(claim_path(run_dir, job["id"]), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue
            os.write(fd, f"worker {index} pid {os.getpid()} {time.strftime('%H:%M')}".encode())
            os.close(fd)
            run({**job, "cfg": cfg})
            break  # rescan from the top: keep the priority order
        else:
            return  # nothing left for this worker


def status(run_dir: Path, n_workers: int, t0: float, deadline: float) -> str:
    """Progress from the files alone: done / running (claimed) / queued per block, ETA."""
    jobs = json.loads((run_dir / "jobs.json").read_text())
    cfg = load_config(run_dir / "config.yaml")
    guess = cfg.get("guess_seconds", {"A": 40, "B": 5400, "C": 30})
    now = time.time()
    rows, durations = {}, {}
    running = []
    for j in jobs:
        j["block"] = j.get("name", j["block"])  # B trees: one line per named tree group
        b = j["block"]
        r = rows.setdefault(b, {"total": 0, "done": 0, "errors": 0, "running": 0})
        r["total"] += 1
        out = Path(j["out_job"])
        if out.exists():
            r["done"] += 1
            try:
                d = json.loads(out.read_text())
                r["errors"] += "error" in d
                durations.setdefault(b, []).append(d.get("wall_seconds", 0))
            except ValueError:
                pass
        elif claim_path(run_dir, j["id"]).exists():
            r["running"] += 1
            running.append((j, claim_path(run_dir, j["id"]).stat().st_mtime))
    mean = {b: np.mean(durations[b]) if durations.get(b) else guess.get(b, guess.get("B", 3600))
            for b in rows}  # fmt: skip
    left = sum(
        mean[j["block"]]
        for j in jobs
        if not Path(j["out_job"]).exists() and not claim_path(run_dir, j["id"]).exists()
    )
    left += sum(max(mean[j["block"]] - (now - st), 0) for j, st in running)  # fmt: skip
    eta = left / max(n_workers, len(running), 1)  # other launchers may add workers
    finish = time.strftime("%H:%M", time.localtime(now + eta))
    lines = [f"{time.strftime('%H:%M')}  elapsed {(now - t0) / 3600:.2f} h, estimated left "
             f"{eta / 3600:.1f} h (finish ~{finish}), {n_workers} workers, "
             f"{len(running)} jobs running"]  # fmt: skip
    for b, r in sorted(rows.items()):
        bar = "#" * int(20 * r["done"] / r["total"])
        lines.append(f"  {b}: {r['done']:4d}/{r['total']:4d} [{bar:20s}] running {r['running']}, "
                     f"errors {r['errors']}, mean {mean[b] / 60:.1f} min/job")  # fmt: skip
    for j, st in running:
        if j["kind"] == "tree":
            steps = 0
            try:
                steps = len(json.loads(Path(j["out"]).read_text())["steps"])
            except (OSError, ValueError, KeyError):
                pass
            lines.append(f"    tree {j['id'][:70]}: {steps} steps, {(now - st) / 60:.0f} min")
    if now > deadline:
        lines.append("  deadline passed: workers start no new jobs")
    return "\n".join(lines)


# %%
if __name__ == "__main__":
    if "--worker" in sys.argv:  # run_06_overnight.py --worker <run_dir> <index> <slots> <deadline>
        k = sys.argv.index("--worker")
        rd, idx, slots, dl = sys.argv[k + 1 : k + 5]
        worker(Path(rd), int(idx), int(slots), float(dl))
        sys.exit()

    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "configs/06_overnight.yaml")
    resume = len(sys.argv) > 2 and not sys.argv[2].startswith("--")
    run_dir = Path(sys.argv[2]) if resume else make_run_dir(cfg)
    for sub in ("jobs", "trees", "claims"):
        (run_dir / sub).mkdir(exist_ok=True)
    if not (run_dir / "jobs.json").exists():
        sel = select_buildings(cfg)
        (run_dir / "buildings.json").write_text(json.dumps(sel, indent=1))
        jobs = make_jobs(cfg, sel, run_dir)
        if "--limit" in sys.argv:  # quick test: only the first N jobs of each block
            k = int(sys.argv[sys.argv.index("--limit") + 1])
            jobs = [j for b in "ABC" for j in [x for x in jobs if x["block"] == b][:k]]
        (run_dir / "jobs.json").write_text(
            json.dumps([{k: v for k, v in j.items() if k != "cfg"} for j in jobs], default=_json)
        )
    if "--dry" in sys.argv:
        sys.exit()
    if "--reset-claims" in sys.argv:  # after a crash: claims without a result are freed
        for c in (run_dir / "claims").glob("*.claim"):
            if not (run_dir / "jobs" / f"{c.stem}.json").exists():
                c.unlink()
    if "--workers" in sys.argv:  # overrides n_workers, e.g. to add workers to a running run
        cfg["n_workers"] = int(sys.argv[sys.argv.index("--workers") + 1])
    n = safe_workers(cfg["n_workers"], per_worker=6)
    k0 = int(sys.argv[sys.argv.index("--first-index") + 1]) if "--first-index" in sys.argv else 0
    t0 = time.time()
    deadline = t0 + cfg["deadline_hours"] * 3600
    slots = k0 + max(1, int(cfg["B"]["max_tree_share"] * n))  # indices below may run trees
    print(f"{n} workers {k0}..{k0 + n - 1} ({slots} may run search trees) -> {run_dir}", flush=True)
    log = open(run_dir / "workers.log", "a")
    procs = [
        subprocess.Popen(
            [sys.executable, __file__, "--worker", str(run_dir), str(i), str(slots), str(deadline)],
            stdout=log, stderr=log, start_new_session=True,
        )
        for i in range(k0, k0 + n)
    ]  # fmt: skip
    with open(run_dir / "workers.pid", "a") as f:  # several launchers may share a run
        f.write(" ".join(str(p.pid) for p in procs) + "\n")
    last_log = 0.0
    while any(p.poll() is None for p in procs):
        text = status(run_dir, max(sum(p.poll() is None for p in procs), live_workers(run_dir)),
                      t0, deadline)  # fmt: skip
        (run_dir / "status.txt").write_text(text + "\n")
        if time.time() - last_log > 600:
            print(text, flush=True)
            last_log = time.time()
        time.sleep(60)
    print(status(run_dir, 0, t0, deadline), flush=True)
    print(f"all workers finished after {(time.time() - t0) / 3600:.1f} h -> {run_dir}", flush=True)
