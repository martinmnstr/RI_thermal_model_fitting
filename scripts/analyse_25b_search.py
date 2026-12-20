# %% [markdown]
# notes/25b: answers to the report's #verify notes in "Search and structures" (runs 12 + 13,
# whole dataset, 4 training weeks). Reads the tree JSONs only (no fitting).
#   uv run --no-sync python scripts/analyse_25b_search.py
# Writes runs/<date>_25b_verify_search/ (trees.csv, steps.csv, tables.md), or into the run dir
# given as argument.
# Tree set as in figures_presentation.struct_1213: finished trees, one per building, run 12 first.

# %%
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rcfit.runs import make_run_dir

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
R12 = RUNS / "20261020_002844_12_final"
R13 = RUNS / "20261020_010857_13_full"
H = {"15min": "rmse_1", "1h": "rmse_4", "6h": "rmse_24", "24h": "rmse_96", "kw": "loss_kstep_w"}
FIELDS = r"age(\d)_Use(\d+)_setB(\d)_mass(\w{3})_size(\d+)_SoProt(\d)_roo(\d)_BSE(\d)_vent(\d)"


def move_type(move: str | None) -> str:
    """'wall z1-z3' -> 'wall z-z', 'floor on z2' -> 'floor', None -> 'stop'."""
    if move is None:
        return "stop"
    m = re.sub(r"([zh])\d+", r"\1", move)
    return {"floor on z": "floor", "solar on h": "solar h"}.get(m, m)


def move_class(t: str) -> str:
    """Coarse move class as in f04."""
    if t in ("floor", "stop"):
        return t
    return {"wall": "wall / mass node", "edge": "direct edge", "solar": "solar on mass"}[
        t.split()[0]
    ]


def node_names(net: dict, rooms: list[str]) -> dict:
    """Node index -> room name / hidden label; hidden nodes named by their room neighbours."""
    nz = net["n_zones"]
    names = {i: r for i, r in enumerate(rooms)} | {-1: "amb"}
    heat = net.get("heat") or list(range(nz))
    for h in range(nz, nz + net["n_hidden"]):
        nb = sorted(names.get(b if a == h else a, "h") for a, b in net["edges"] if h in (a, b))
        kind = "floor" if h in heat else "mass"
        names[h] = f"{kind}({'+'.join(n for n in nb if not n.startswith(('floor', 'mass')))})"
    return names


def room_level(net: dict, rooms: list[str]) -> str:
    """Hidden nodes by kind and attached rooms (e.g. floor(living), mass(bath+living+amb))."""
    nm = node_names(net, rooms)
    return ";".join(sorted(nm[h] for h in range(net["n_zones"], net["n_zones"] + net["n_hidden"])))


def full_graph(net: dict, rooms: list[str]) -> str:
    """Exact network with room names: edges, heat entry, solar (hidden nodes by neighbours)."""
    nm = node_names(net, rooms)
    nz = net["n_zones"]
    heat = net.get("heat") or list(range(nz))
    e = sorted("-".join(sorted((nm[a], nm[b]))) for a, b in net["edges"])
    s = sorted(nm[k] for k in net["solar"])
    h = sorted(f"{rooms[i]}>{nm[k]}" for i, k in enumerate(heat))
    return f"E[{','.join(e)}] S[{','.join(s)}] H[{','.join(h)}]"


def signature(net: dict, nz: int) -> str:
    """Type signature as in figures_presentation.signature: counts of hidden-node motifs."""
    heat = net.get("heat") or list(range(nz))
    nb: dict = {k: [] for k in range(nz, nz + net["n_hidden"])}
    for a, b in net["edges"]:
        for x, y in ((a, b), (b, a)):
            if x >= nz:
                nb[x].append(y)
    c = dict.fromkeys("FWEMO", 0)
    for h, ns in nb.items():
        zs = sum(0 <= k < nz for k in ns)
        amb, hh = -1 in ns, sum(k >= nz for k in ns)
        if h in heat:
            c["F"] += 1
        elif zs == 2 and not amb and not hh:
            c["W"] += 1
        elif zs == 1 and amb and not hh:
            c["E"] += 1
        elif zs == 1 and not amb and not hh:
            c["M"] += 1
        else:
            c["O"] += 1
    sol = sum(k >= nz for k in net["solar"])
    return " ".join(f"{k}{v}" for k, v in c.items()) + f" S{sol}"


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, steps, seen = [], [], set()
    for run in (R12, R13):
        for p in sorted((run / "trees").glob("*.json")):
            d = json.loads(p.read_text())
            bld = Path(d["path"]).stem
            if not d.get("done") or bld in seen:
                continue
            seen.add(bld)
            net, nz = d["network"], d["network"]["n_zones"]
            rooms = [re.sub(r"^room_\d+_", "", r) for r in d["rooms"]]
            heat = net.get("heat") or list(range(nz))
            f = re.search(FIELDS, bld)
            pt = d.get("path_tests") or {}
            n_fwd, sec, after, stop = 0, 0.0, [], "?"
            for i, st in enumerate(d["steps"]):
                sec += sum(
                    c.get("seconds", 0) + c.get("screen_seconds", 0) for c in st["candidates"]
                )
                after.append(n_fwd)
                if st["phase"] != "forward":
                    continue
                mv = st["accepted"]
                cand = st["candidates"]
                ok = [c for c in cand if not c.get("screened_out") and np.isfinite(c["nll"])]
                vl = sorted(c["val_loss"] for c in ok)
                pnet = network_hidden(st, cand)
                types = [move_class(move_type(c["move"])) for c in cand]
                win = min(ok, key=lambda c: c["val_loss"])
                steps.append(
                    {
                        "building": bld,
                        "k": n_fwd + 1,
                        "accepted": move_class(move_type(mv)),
                        "best": move_class(move_type(win["move"])),
                        "parent_hidden": pnet,
                        "cap": nz + 3,
                        "n_cand": len(cand),
                        **{f"off_{t}": types.count(t) for t in set(types)},
                        "rel_gap12": (vl[1] - vl[0]) / vl[0] if len(vl) > 1 else np.nan,
                        "parent_val": st_parent_val(d, i),
                        "best_val": vl[0],
                    }
                )
                if mv:
                    n_fwd += 1
                    after[-1] = n_fwd
                else:
                    stop = "threshold"
            if stop == "?":
                stop = "max_steps" if n_fwd >= 25 else "no candidates"
            start = pt.get("start") or {}
            row = {
                "building": bld,
                "run": "12" if run == R12 else "13",
                "vent": int(f.group(9)) if f else 1,
                "rooms": nz,
                "age": int(f.group(1)) if f else np.nan,
                "setback": int(f.group(3)) if f else np.nan,
                "mass": f.group(4) if f else "real",
                "size": int(f.group(5)) if f else np.nan,
                "glazing": int(f.group(6)) if f else np.nan,
                "bse": int(f.group(8)) if f else np.nan,
                "loc": bld.split("_wet")[-1][:4],
                "real": "wetReal" in bld,
                "n_params": d["n_params"],
                "n_params_start": int(d["start"]["n_params"]),
                "hidden": net["n_hidden"],
                "floors": sum(h >= nz for h in heat),
                "length": n_fwd,
                "stop": stop,
                "core_h": sec / 3600,
                "val_start": float(d["start"]["val_loss"]),
                "val_final": d["val_loss"],
                "signature": signature(net, nz),
                "room_level": room_level(net, rooms),
                "graph": full_graph(net, rooms),
                "edges": len(net["edges"]),
                "solar_hidden": sum(k >= nz for k in net["solar"]),
            }
            for lab, key in H.items():
                row[f"start_{lab}"] = start.get(key)
                row[f"test_{lab}"] = (d.get("test") or {}).get(key)
            row["path"] = [
                (0 if k == "start" else after[int(k) - 1], v.get("rmse_96")) for k, v in pt.items()
            ]
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(steps).fillna({"off_floor": 0})


def network_hidden(st: dict, cand: list) -> int:
    """Hidden nodes of the parent: the parent description '<n> zones, <m> hidden | ...'."""
    return int(re.search(r"(\d+) hidden", st["parent"]).group(1))


def st_parent_val(d: dict, i: int) -> float:
    """Validation loss of the parent at step i: the accepted candidate of the previous
    accepted step, else the start (after the start prune if that was accepted)."""
    for st in reversed(d["steps"][:i]):
        if st["accepted"]:
            if st["phase"] == "phys":
                return st["candidates"][0]["val_loss"]
            return next(c["val_loss"] for c in st["candidates"] if c["move"] == st["accepted"])
    return float(d["start"]["val_loss"])


T, S = load()
# optional argument: an existing run dir to overwrite (f04 reads its steps.csv)
OUTDIR = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else make_run_dir({"name": "25b_verify_search", "source": [str(R12), str(R13)]})
)
T.drop(columns="path").to_csv(OUTDIR / "trees.csv", index=False)
S.to_csv(OUTDIR / "steps.csv", index=False)
MD: list[str] = []


def out(s: str = "") -> None:
    print(s)
    MD.append(s)


def table(df: pd.DataFrame, fmt: str = "{:.3f}") -> None:
    """Markdown table (no tabulate in the env)."""
    head = ["", *map(str, df.columns)]
    rows = [
        [str(i), *(fmt.format(v) if isinstance(v, float) else str(v) for v in r)]
        for i, r in zip(df.index, df.to_numpy(), strict=True)
    ]
    out("\n".join("| " + " | ".join(x) + " |" for x in [head, ["---"] * len(head), *rows]) + "\n")


sp = lambda a, b: a.rank().corr(b.rank())  # noqa: E731
VN = {1: "mech", 0: "nat"}
vc0 = T.vent.value_counts().to_dict()
out(f"# 25b verify search (runs 12 + 13)\n\ntrees: {len(T)}, by vent {vc0},")
out(f"real houses {T.real.sum()}, run 12 / 13: {T.run.value_counts().to_dict()}\n")


def levels(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Median test level per ventilation type."""
    return pd.DataFrame(
        {VN[v]: {"n": (df.vent == v).sum(), **df[df.vent == v][cols].median()} for v in (1, 0)}
    ).T


# %% item 3 + tab-levels: levels and final / start ratios
T["test_sqrtkw"], T["start_sqrtkw"] = np.sqrt(T["test_kw"]), np.sqrt(T["start_kw"])
labs = ["15min", "1h", "6h", "24h", "sqrtkw"]
out("## Levels: test window, median over buildings (K; sqrtkw = sqrt(test kstep_w))")
table(levels(T, [f"test_{h}" for h in labs]))
out("simulated only (958)")
table(levels(T[~T.real], [f"test_{h}" for h in labs]))
rat = {}
for v in (1, 0):
    s = T[T.vent == v]
    r = {h: (s[f"test_{h}"] / s[f"start_{h}"]).median() for h in ["15min", "1h", "6h", "24h"]}
    r |= {h: (s[f"test_{h}"] / s[f"start_{h}"]).median() for h in ["kw", "sqrtkw"]}
    r["share_worse_24h"] = (s["test_24h"] > s["start_24h"]).mean()
    r["share_worse_kw"] = (s["test_kw"] > s["start_kw"]).mean()
    rat[VN[v]] = r
out("## Final / start, median of per-building ratios (test window)")
table(pd.DataFrame(rat).T)
rm = [T[T.vent == v].test_24h.median() / T[T.vent == v].start_24h.median() for v in (1, 0)]
out(f"ratio of medians (alternative definition), 24 h: mech {rm[0]:.3f}, nat {rm[1]:.3f}\n")

# %% item 5: signatures
out("## Structure signatures")
for col, what in [
    ("signature", "type signature F W E M O S (hidden-node motif counts + solar on hidden)"),
    ("room_level", "room-level hidden nodes (kind + attached rooms)"),
    ("graph", "exact graph with room names (edges, solar, heat entry)"),
]:
    vc = T[col].value_counts()
    top = vc.head(10).sum() / len(T)
    out(
        f"- {what}: {len(vc)} distinct, {(vc == 1).sum()} unique (occur once), "
        f"largest class {vc.iloc[0]} trees ({vc.index[0]!s:.60}), top 10 cover {top:.0%}"
    )
    for v in (1, 0):
        vv = T[T.vent == v][col].value_counts()
        out(f"  - {VN[v]}: {len(vv)} distinct, {(vv == 1).sum()} unique of {(T.vent == v).sum()}")
T["sig_rooms"] = T["rooms"].astype(str) + "r " + T["signature"]
vc = T["sig_rooms"].value_counts()
out(f"- type signature + room count: {len(vc)} distinct, {(vc == 1).sum()} unique")
fl = T["signature"].str.extract(r"F(\d) W(\d) E(\d) M(\d) O(\d) S(\d)").astype(int)
vc = (fl[0].astype(str) + "F" + fl[1].astype(str) + "W").value_counts()
out(f"- coarse (floors, walls only): {len(vc)} distinct; top 5: {vc.head(5).to_dict()}")
dup = T[T.graph.duplicated(keep=False)]
out(
    f"- trees sharing an exact graph: {len(dup)}, "
    f"their length: {dup.length.value_counts().to_dict()}"
)
out("\nTop 10 type signatures:")
table(T["signature"].value_counts().head(10).to_frame("trees"), "{:.0f}")

# %% item 5: other numbers of the todo list
first = S[S.k == 1]
f1 = (first.accepted == "floor").mean()
f1s = (first[first.accepted != "stop"].accepted == "floor").mean()
out("## Todo-list numbers")
out(f"- first accepted move floor: {f1:.3f} of {len(first)} (of trees with >= 1 step: {f1s:.3f})")
out(
    f"- trees with a floor node: {(T.floors > 0).sum()} of {len(T)}, median {T.floors.median():.0f}"
)
for v in (1, 0):
    s = T[T.vent == v]
    q = s.length.quantile([0.25, 0.5, 0.75]).to_numpy()
    out(
        f"- {VN[v]}: length median {q[1]:.0f} (IQR {q[0]:.0f}-{q[2]:.0f}, max {s.length.max()}); "
        f"rho params vs 24h {sp(s.n_params, s.test_24h):+.2f}; "
        f"rho rooms vs length {sp(s.rooms, s.length):+.2f}"
    )
out(
    f"- pooled: rho params vs 24h {sp(T.n_params, T.test_24h):+.2f}, "
    f"rooms vs length {sp(T.rooms, T.length):+.2f}, length vs core-h {sp(T.length, T.core_h):.2f}; "
    f"median core-h {T.core_h.median():.2f}"
)
out(f"- end worse than start at 24 h: {(T.test_24h > T.start_24h).sum()} of {len(T)}")
out(f"- stop reason: {T.stop.value_counts().to_dict()}\n")

# %% item 1: why floors phase out; what is offered per step
S["has_floor_offer"] = S["off_floor"] > 0
S["at_cap"] = S["parent_hidden"] >= S["cap"]
S["vent"] = S["building"].map(T.set_index("building")["vent"])
g = S.groupby("k")
acc = S[S.accepted != "stop"].groupby("k")["accepted"]
ph = pd.DataFrame(
    {
        "trees": g.size(),
        "stop": g["accepted"].apply(lambda x: (x == "stop").mean()),
        "floor_acc": acc.apply(lambda x: (x == "floor").mean()),
        "floor_offered": g["has_floor_offer"].mean(),
        "at_hidden_cap": g["at_cap"].mean(),
        "all_floors_taken": (~S.has_floor_offer & ~S.at_cap).groupby(S.k).mean(),
        "n_cand": g["n_cand"].median(),
        "off_floor": g["off_floor"].mean(),
        "off_wall": g["off_wall / mass node"].mean(),
        "off_edge": g["off_direct edge"].mean(),
    }
)
out("## Per forward step k (all trees still searching at k)")
out(
    "floor_acc = share of accepted moves that are floors; floor_offered = trees with a floor "
    "move in the candidate set; at_hidden_cap = parent at rooms + 3 hidden nodes (no floor / "
    "wall moves)"
)
table(ph.loc[1:16], "{:.2f}")
T["cap_reached"] = T["hidden"] >= T["rooms"] + 3
for v in (1, 0):
    out(f"- {VN[v]}: final trees at the hidden cap {T[T.vent == v].cap_reached.mean():.2f}")
out()
S.to_csv(OUTDIR / "steps.csv", index=False)

# %% item 4: near ties, correlates of length and of ending worse
out("## Selection: near ties and correlates")
fw = S[S.accepted != "stop"]
out(
    f"- accepted steps (n {len(fw)}): best vs 2nd-best validation loss closer than 0.5 %: "
    f"{(fw.rel_gap12 < 0.005).mean():.2f}, than 1 % (the acceptance threshold): "
    f"{(fw.rel_gap12 < 0.01).mean():.2f}"
)
for k in (1, 2, 3, 5, 8):
    x = fw[fw.k == k].rel_gap12
    out(f"  - k {k}: share < 1 %: {(x < 0.01).mean():.2f}, median gap {x.median():.3f}")
T["worse"] = T.test_24h > T.start_24h
T["val_gain"] = 1 - T.val_final / T.val_start
T["test_gain_kw"] = 1 - T.test_kw / T.start_kw
T["added_params"] = T.n_params - T.n_params_start
T["mass_c"] = T["mass"].map({"lig": 0, "mid": 1, "hea": 2})
num = ["rooms", "age", "mass_c", "size", "setback", "glazing", "bse", "start_24h", "start_kw"]
tgts = ["length", "n_params", "added_params", "hidden", "floors", "test_24h", "test_kw", "worse"]
cor = {}
for v in (1, 0):
    s = T[(T.vent == v) & ~T.real]
    for tgt in tgts:
        cor[(VN[v], tgt)] = {c: sp(s[c], s[tgt].astype(float)) for c in num}
out("Spearman within ventilation (958 simulated; age code 1 = 2020, 3 = 1980; mass light->heavy)")
table(pd.DataFrame(cor).T, "{:+.2f}")
sims = T[~T.real]
cols = ["length", "hidden", "floors", "added_params", "test_24h", "worse", "cap_reached"]
for by in ("setback", "age", "loc"):
    out(f"median (worse, cap_reached: share) by ventilation x {by}:")
    tab = sims.groupby(["vent", by])[cols].median()
    tab[["worse", "cap_reached"]] = sims.groupby(["vent", by])[["worse", "cap_reached"]].mean()
    tab["n"] = sims.groupby(["vent", by]).size()
    table(tab, "{:.2f}")
for v in (1, 0):
    s = T[T.vent == v]
    w, b = s[s.worse], s[~s.worse]
    out(
        f"- {VN[v]}: worse {s.worse.mean():.2f}; rho length vs val gain "
        f"{sp(s.length, s.val_gain):+.2f}, "
        f"vs test kstep_w gain {sp(s.length, s.test_gain_kw):+.2f}; "
        f"rho val gain vs test kstep_w gain {sp(s.val_gain, s.test_gain_kw):+.2f}"
    )
    out(
        f"  - worse vs not: median length {w.length.median():.0f} / {b.length.median():.0f}, "
        f"start 24 h {w.start_24h.median():.3f} / {b.start_24h.median():.3f}, "
        f"val gain {w.val_gain.median():.3f} / {b.val_gain.median():.3f}"
    )
    short = s[s.length <= 1]
    out(f"  - length 0 or 1: {len(short) / len(s):.2f}; worse among them {short.worse.mean():.2f}")
out()

# %% item 2: f06 per-tree checks
out("## f06 checks")
for v in (1, 0):
    s = T[T.vent == v]
    out(
        f"- {VN[v]}: rho params vs 15min {sp(s.n_params, s.test_15min):+.2f}, "
        f"24h {sp(s.n_params, s.test_24h):+.2f}, kstep_w {sp(s.n_params, s.test_kw):+.2f}; "
        f"added params vs 24h {sp(s.added_params, s.test_24h):+.2f}, "
        f"vs kstep_w {sp(s.added_params, s.test_kw):+.2f}; "
        f"rho 24h vs kstep_w {sp(s.test_24h, s.test_kw):+.2f}, "
        f"15min vs 24h {sp(s.test_15min, s.test_24h):+.2f}"
    )
    for r in (5, 6, 7):
        x = s[s.rooms == r]
        out(
            f"  - {r} rooms (n {len(x)}): params median {x.n_params.median():.0f} "
            f"[{x.n_params.min()}-{x.n_params.max()}], start {x.n_params_start.median():.0f}; "
            f"rho params vs 24h {sp(x.n_params, x.test_24h):+.2f}, 24h {x.test_24h.median():.2f}"
        )
hi = T[T.n_params >= 75]
out(
    f"- trees with >= 75 parameters: {len(hi)}; rooms {hi.rooms.value_counts().to_dict()}, "
    f"vent {hi.vent.value_counts().to_dict()}, at hidden cap {hi.cap_reached.mean():.2f}, "
    f"setback {hi.setback.mean():.2f}, length median {hi.length.median():.0f}, "
    f"mass {hi['mass'].value_counts().to_dict()}, loc {hi['loc'].value_counts().to_dict()}"
)
out(f"  - all trees > 70 params: rooms {T[T.n_params > 70].rooms.value_counts().to_dict()}")
hist = pd.cut(T.n_params, range(30, 95, 5)).value_counts().sort_index()
out(f"- trees per 5-parameter bin from 30: {hist.to_list()}")
(OUTDIR / "tables.md").write_text("\n".join(MD) + "\n")
print(f"wrote {OUTDIR}")
