"""Experiment configs and run directories."""

import os
import resource
from datetime import datetime
from pathlib import Path

import yaml

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"


def load_config(path: str | Path) -> dict:
    """Load a YAML experiment config."""
    with open(path) as f:
        return yaml.safe_load(f)


def make_run_dir(cfg: dict) -> Path:
    """Create runs/<date>_<name>/ and store a copy of the config in it."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / f"{stamp}_{cfg['name']}"
    run_dir.mkdir(parents=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return run_dir


def free_tasks() -> int | None:
    """Threads/processes we may still start: the tightest cgroup pids limit (pids.max -
    pids.current) on the path of this process. None if there is no limit.

    On the GPU server the login slice is capped (TasksMax=256 for all of a user's
    threads, including VS Code and Claude); hitting it crashes everything with EAGAIN.
    """
    try:
        rel = Path("/proc/self/cgroup").read_text().strip().split(":", 2)[2]
    except (OSError, IndexError):
        return None
    free = None
    d = Path("/sys/fs/cgroup") / rel.lstrip("/")
    while d != Path("/sys/fs/cgroup").parent:
        try:
            limit = (d / "pids.max").read_text().strip()
            if limit != "max":
                n = int(limit) - int((d / "pids.current").read_text())
                free = n if free is None else min(free, n)
        except OSError:
            pass
        d = d.parent
    return free


def cpu_quota() -> int | None:
    """CPU cores we may use: the tightest cgroup cpu.max quota on the path of this process
    (or the affinity mask if smaller). None if neither limits.

    On the GPU server the user slice is capped at 8 cores (cpu.max 800000 100000): more
    single-threaded workers than that only share the 8 cores (notes/06_overnight.md).
    """
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    try:
        rel = Path("/proc/self/cgroup").read_text().strip().split(":", 2)[2]
    except (OSError, IndexError):
        return cores
    d = Path("/sys/fs/cgroup") / rel.lstrip("/")
    while d != Path("/sys/fs/cgroup").parent:
        try:
            quota, period = (d / "cpu.max").read_text().split()
            if quota != "max":
                n = max(1, int(quota) // int(period))
                cores = n if cores is None else min(cores, n)
        except (OSError, ValueError):
            pass
        d = d.parent
    return cores


def user_threads() -> int | None:
    """Threads of all processes owned by this user (what RLIMIT_NPROC counts).
    None if /proc is unavailable."""
    uid, total = os.getuid(), 0
    try:
        pids = [p for p in os.listdir("/proc") if p.isdigit()]
    except OSError:
        return None
    for pid in pids:
        try:
            status = Path(f"/proc/{pid}/status").read_text()
        except OSError:  # process exited or not readable
            continue
        fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
        if int(fields["Uid"].split()[0]) == uid:
            total += int(fields["Threads"])
    return total


def safe_workers(requested: int, per_worker: int = 6, reserve: int = 40) -> int:
    """Cap a worker-process count at the CPU quota, below the cgroup task limit and
    below the per-user RLIMIT_NPROC soft limit.

    RLIMIT_NPROC counts all threads of the user across all processes. The launcher's
    own soft limit is used; interactive sessions (shell, editor, Claude) keep the 512
    default, so do NOT raise the launcher's limit with `ulimit -u`, or the workers can
    push the user past 512 and those sessions can no longer fork.

    per_worker: threads one spawned fit worker uses (CPU torch with 1 thread: ~6).
    reserve: tasks kept free for the shell, editor and Claude session.
    """
    n, limit = requested, None
    free = free_tasks()
    if free is not None and (free - reserve) // per_worker < n:
        n, limit = (free - reserve) // per_worker, "cgroup pids"
    soft, _ = resource.getrlimit(resource.RLIMIT_NPROC)
    threads = user_threads() if soft != resource.RLIM_INFINITY else None
    if threads is not None and (soft - threads - reserve) // per_worker < n:
        n, limit = (soft - threads - reserve) // per_worker, "RLIMIT_NPROC"
    cores = cpu_quota()
    if cores is not None and cores < n:
        n, limit = cores, "cpu quota"
    n = max(1, n)
    if n < requested:
        print(f"safe_workers: {requested} requested, {free} tasks free, {threads}/{soft} "
              f"user threads, {cores} cores -> using {n} ({limit})", flush=True)  # fmt: skip
    return n


def data_dir() -> Path:
    """Dataset root from the RCFIT_DATA env var."""
    return Path(os.environ["RCFIT_DATA"])
