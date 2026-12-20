#!/usr/bin/env bash
# Filler governor for a run_06_overnight.py run (run 13): every TICK seconds, size the run to
# the free cores and threads, so higher-priority jobs always get their cores first.
#   target = min(CORES - busy other processes, (MAX_THREADS - user threads + 6 * live) // 6)
# writes it to <run>/max_workers (workers with index >= target exit after their current
# tree, nothing is killed) and starts a new launcher with --first-index for missing workers
# (at most MAX_LAUNCH per tick, never above MAX_THREADS projected user threads).
# Jobs not started yet can be given headroom in <run>/reserve, one line each:
#   <cores> <threads> <seen 0/1> <substring of the command line>
# A line holds its cores/threads minus what the matching processes (and their children)
# use now; it is dropped once its processes were seen and have ended.
# Stops when no job of the run is left unclaimed and no worker is live.
# Run from the repo root with the env set (.env, PYTHONPATH, *_NUM_THREADS=1), e.g.
#   nohup scripts/governor.sh configs/13_full.yaml runs/<date>_13_full > runs/13_governor.log 2>&1 &
# Pause: echo 0 > <run>/max_workers and kill the governor (workers finish their trees).
set -u
CFG=${1:?config}
RUN=${2:?run dir}
TICK=${TICK:-120}
CORES=${CORES:-56}
MAX_THREADS=${MAX_THREADS:-440}
MAX_LAUNCH=${MAX_LAUNCH:-10}
PY=${PY:-.venv/bin/python}
RUN=$(cd "$RUN" && pwd)  # one spelling, so workers of all launchers match

while true; do
    # prints a log line, then "<n> <first index>" (n = 0: nothing to start, n < 0: stop)
    out=$("$PY" - "$RUN" "$CORES" "$MAX_THREADS" "$MAX_LAUNCH" <<'EOF'
import json, os, sys, time
from pathlib import Path

run, cores, max_threads, max_launch = Path(sys.argv[1]), *map(int, sys.argv[2:5])
PER_WORKER, PER_LAUNCHER = 6, 2  # threads: a CPU fit worker ~5-6, a launcher 2
uid, hz, me = os.getuid(), os.sysconf("SC_CLK_TCK"), os.getpid()


def scan():
    procs = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            if d.stat().st_uid != uid:
                continue
            f = (d / "stat").read_text().rsplit(")", 1)[1].split()
            argv = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        argv = [a.decode(errors="replace") for a in argv]
        procs[int(d.name)] = (int(f[11]) + int(f[12]), int(f[17]), argv, int(f[1]))
    return procs


p0 = scan()
time.sleep(5)
p1 = scan()
threads = sum(v[1] for v in p1.values())
pcpu = {pid: 100 * (v[0] - p0[pid][0]) / hz / 5 if pid in p0 else 0 for pid, v in p1.items()}
live, busy = set(), 0
for pid, (_, _, argv, _) in p1.items():
    if "--worker" in argv and str(run) in argv:  # a worker of this run: index after run dir
        live.add(int(argv[argv.index(str(run)) + 1]))
        continue
    if str(run) in argv or pid == me:  # its launchers, the governor
        continue
    busy += pcpu[pid] > 50
res_cores = res_threads = 0  # headroom for jobs that have not (fully) started yet
lines, keep = [], []
if (run / "reserve").exists():
    lines = [ln.split(maxsplit=3) for ln in (run / "reserve").read_text().splitlines() if ln.strip()]
for c, t, seen, pat in lines:
    match = {pid for pid, v in p1.items() if pat in " ".join(v[2])}
    while True:  # add children (spawn workers do not carry the pattern)
        more = {pid for pid, v in p1.items() if v[3] in match} - match
        if not more:
            break
        match |= more
    if match:
        seen = "1"
    elif seen == "1":
        continue  # started and finished: drop the line
    keep.append(f"{c} {t} {seen} {pat}")
    res_cores += max(0, int(c) - sum(pcpu[pid] > 50 for pid in match))
    res_threads += max(0, int(t) - sum(p1[pid][1] for pid in match))
if lines:
    (run / "reserve").write_text("".join(f"{k}\n" for k in keep))
cap_threads = max_threads - res_threads
target = min(cores - busy - res_cores, (cap_threads - threads + PER_WORKER * len(live)) // PER_WORKER)
target = max(0, target)
tmp = run / "max_workers.tmp"
tmp.write_text(f"{target}\n")
tmp.replace(run / "max_workers")
jobs = json.loads((run / "jobs.json").read_text())
done = sum((run / "jobs" / f"{j['id']}.json").exists() for j in jobs)
free = sum(not (run / "jobs" / f"{j['id']}.json").exists()
           and not (run / "claims" / f"{j['id']}.claim").exists() for j in jobs)
n = min(target - len(live), max_launch, free,
        (cap_threads - threads - PER_LAUNCHER) // PER_WORKER)
k = 0
if n > 0:  # lowest block of n free indices below target (draining workers leave gaps)
    while any(i in live for i in range(k, k + n)):
        k += 1
    n = min(n, target - k)
print(f"{time.strftime('%H:%M')} user threads {threads}, busy other {busy}, reserved"
      f" {res_cores} cores {res_threads} threads, live {len(live)}"
      f" {sorted(live)}, target {target}, jobs done {done}/{len(jobs)}, unclaimed {free}")
print(-1 if free == 0 and not live else max(n, 0), k)
EOF
)
    echo "${out%$'\n'*}"
    read -r n k <<< "${out##*$'\n'}"
    if [ "${n:-0}" -lt 0 ]; then
        echo "$(date +%H:%M) no jobs left and no live workers: governor stops"
        break
    fi
    if [ "${n:-0}" -gt 0 ]; then
        echo "$(date +%H:%M) starting $n workers from index $k"
        setsid nohup "$PY" scripts/run_06_overnight.py "$CFG" "$RUN" --workers "$n" \
            --first-index "$k" >> "$RUN/launchers.log" 2>&1 < /dev/null &
    fi
    sleep "$TICK"
done
