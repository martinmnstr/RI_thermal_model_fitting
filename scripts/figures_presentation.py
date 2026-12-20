# %% [markdown]
# Figures of the result presentation; its loaders are shared with scripts/figures_report.py.
# Regenerates every figure from the analysis files of the runs (no fitting).
#   uv run --no-sync python scripts/figures_presentation.py            # all figures
#   uv run --no-sync python scripts/figures_presentation.py f09 b21    # name prefixes
#   uv run --no-sync python scripts/figures_presentation.py --report  # report versions
# Writes docs/figures/<name>.{svg,pdf,png} and the pooled run 14 + 15
# augmentation table runs/<run15>/analysis/pooled_14_15.{csv,md}.
# --report: the figures used in docs/report/main.typ (IEEE two columns on A4), at column or text
# width, 8 pt serif fonts as the IEEE template asks, without headline and data line (those go into
# the caption), to docs/report/figures/. Since 2026-11-24 the report figures are drawn by
# scripts/figures_report.py in the report style (scripts/report_style.py); --report makes none.
# Runs 16b and 17 are finished (2026-10-21); their analysis files are final.

# %%
import ast
import json
import re
import sys
import textwrap
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
REPORT = "--report" in sys.argv
OUT = ROOT / "docs" / "report" / "figures" if REPORT else ROOT / "docs" / "figures"
REPORT_FIGS = ()  # all report figures: scripts/figures_report.py (report style, 2026-11-24)
R06 = RUNS / "20261018_031523_06_overnight"
R07 = RUNS / "20261018_170549_07_trees"
R09 = RUNS / "20261019_092419_09_day"
R12 = RUNS / "20261020_002844_12_final"
R13 = RUNS / "20261020_010857_13_full"
R14 = RUNS / "20261020_013619_14_augtree"
R15 = RUNS / "20261020_114831_15_augtree72"
NEST = RUNS / "20261020_123838_15_nest_full"
NN16 = RUNS / "20261020_214234_16_nn_augment"
NN16B = RUNS / "20261021_023359_16b_nn_length"
R17A = RUNS / "20261021_024448_17_constrained_fixed"
R22K = RUNS / "20261022_170633_22k_fixedmodels"
R23 = RUNS / "20261022_235039_23_final_w12"
R23A = RUNS / "23_final"  # scripts/analyse_23_final.py output (trees.csv, tables.md)
R2326 = RUNS / "20261202_064521_25k_w12_432"  # same script on runs 23 + 26 (432 buildings)
STRUCT = R09 / "analysis" / "structures"

# TUM colours (template theme1.xml)
TUM, DARK, LIGHT, MID = "#0065BD", "#005293", "#98C6EA", "#64A0C8"
ORANGE, GREEN, WGREY, GREY = "#E37222", "#A2AD00", "#DAD7CB", "#999999"
VENT = {1: TUM, 0: ORANGE}
VLAB = {1: "mechanical ventilation", 0: "natural ventilation"}
CM = 1 / 2.54
FULL = (23 * CM, 9.6 * CM)
COL, WIDE = 8.82 * CM, 18.07 * CM  # report: column / text width (charged-ieee on A4)
SCALE = WIDE / FULL[0] if REPORT else 1.0  # report figures without a report size
BLUES = LinearSegmentedColormap.from_list("tum", ["#EEF5FB", LIGHT, MID, TUM, DARK])
HOURS = {1: 0.25, 4: 1, 24: 6, 96: 24}
plt.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 10.5,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "axes.titleweight": "normal",
        "axes.titlelocation": "left",
        "svg.fonttype": "path",
        "pdf.fonttype": 42,
        "axes.edgecolor": "#333333",
        "axes.axisbelow": True,
    }
)
if REPORT:  # print sizes: IEEE body text 10 pt Times, figure labels 8 pt Times
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "TeX Gyre Termes",
                "Times New Roman",
                "Liberation Serif",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7,
        }
    )


def finish(fig: plt.Figure, name: str, title: str, source: str) -> None:
    """Short title top left, source line bottom left; save svg / pdf / png.
    Report mode: neither (the caption carries both)."""
    OUT.mkdir(parents=True, exist_ok=True)
    if REPORT:
        for ext in ("svg", "pdf", "png"):
            fig.savefig(OUT / f"{name}.{ext}", dpi=200)
        plt.close(fig)
        print(f"wrote report/{name}")
        return
    fig.suptitle(title, x=0.012, ha="left", fontsize=12.5, fontweight="bold")
    chars = fig.get_figwidth() * 72 / 3.4  # characters per line at 7.5 pt
    fs = max(6.0, min(7.5, 7.5 * chars / len(source)))  # shrink long source lines first
    lines = textwrap.wrap(source, int(chars * 7.5 / fs))
    if len(lines) > 1:
        print(f"note: {name} source line wraps ({len(lines)} lines)")
    fig.get_layout_engine().set(rect=(0, 0.035 + 0.025 * len(lines), 1, 0.94))
    fig.text(0.012, 0.012, "\n".join(lines), fontsize=fs, color="#555555", ha="left", va="bottom")
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote {name}")


def fsz(pt: float) -> float:
    """Hard-coded font sizes, scaled down in report mode."""
    return pt * 0.8 if REPORT else pt


def new(size: tuple = FULL, report: tuple | None = None, **kw) -> tuple:
    """Slide size; in report mode `report` (width, height) if given, else the slide size scaled."""
    figsize = report if REPORT and report else (size[0] * SCALE, size[1] * SCALE)
    return plt.subplots(figsize=figsize, layout="constrained", **kw)


def md_table(path: Path, heading: str) -> pd.DataFrame:
    """First markdown table after the '## heading...' line, index = first column."""
    lines = path.read_text().splitlines()
    i = next(k for k, s in enumerate(lines) if s.startswith("## " + heading))
    rows = []
    for s in lines[i + 1 :]:
        if s.startswith("## "):
            break
        if s.startswith("|"):
            rows.append([c.strip() for c in s.strip().strip("|").split("|")])
    head, body = rows[0], [r for r in rows[2:]]
    df = pd.DataFrame(body, columns=head).set_index(head[0])
    return df.apply(pd.to_numeric, errors="coerce")


def to_md(df: pd.DataFrame) -> str:
    head = ["", *map(str, df.columns)]
    rows = [
        [str(i), *(f"{v:.3g}" if isinstance(v, float) else str(v) for v in r)]
        for i, r in zip(df.index, df.to_numpy(), strict=True)
    ]
    return "\n".join("| " + " | ".join(x) + " |" for x in [head, ["---"] * len(head), *rows])


def keyed(df: pd.DataFrame) -> pd.DataFrame:
    """Index strings like "(0, 'base')" -> tuples."""
    df.index = [ast.literal_eval(i) if i.startswith("(") else i for i in df.index]
    return df


def hlabels(ax: plt.Axes) -> None:
    ax.set_xscale("log")
    ax.set_xticks(list(HOURS.values()), ["0.25", "1", "6", "24"])
    ax.minorticks_off()
    ax.set_xlabel("forecast horizon / h")


# %% data helpers
def run06_a(run: Path = R06) -> pd.DataFrame:
    """Fixed-model fits of block A on the simulated buildings (run 06 or 22k)."""
    d = pd.read_csv(run / "jobs.csv")
    return d[(d["block"] == "A") & (d["kind"] == "fit") & (d["Use"] < 1000)]


def tree_row(p: Path) -> dict:
    d = json.loads(p.read_text())
    net, nz = d["network"], d["network"]["n_zones"]
    heat = net.get("heat") or list(range(nz))
    secs = sum(
        c.get("seconds", 0) + c.get("screen_seconds", 0)
        for s in d["steps"]
        for c in s["candidates"]
    )
    row = {
        "group": d.get("name") or d.get("variant"),
        "building": Path(d["path"]).stem,
        "done": d["done"],
        "rooms": nz,
        "n_params": d.get("n_params"),
        "hidden": net["n_hidden"],
        "floors": sum(h >= nz for h in heat),
        "core_h": secs / 3600,
        "edges": len(net["edges"]),
        "elements": ",".join([*net.get("disturb", ()), *net.get("augment", ())]),
        "vent": int(re.search(r"vent(\d)", Path(d["path"]).stem).group(1)),
        "file": str(p),
    }
    for w in ("test", "test_late", "test_next"):
        for h, lab in HOURS.items():
            row[f"{w}_{lab}"] = (d.get(w) or {}).get(f"rmse_{h}")
    return row


def trees(run: Path, pattern: str = "*.json") -> pd.DataFrame:
    return pd.DataFrame([tree_row(p) for p in sorted((run / "trees").glob(pattern))])


_POOLED: list = []


def pooled_augtree() -> pd.DataFrame:
    """Per-building ratios augmented tree / plain run-12 tree, runs 14 + 15 pooled."""
    if _POOLED:
        return _POOLED[0]
    plain = trees(R12).query("done").set_index("building")
    parts = []
    for run in (R14, R15):
        t = trees(run).query("done")
        t["run"] = run.name[:15] + ("14" if run == R14 else "15")
        parts.append(t)
    a = pd.concat(parts, ignore_index=True)
    a = a[a["building"].isin(plain.index)].copy()
    cols = [c for c in a.columns if c.startswith("test")] + ["core_h", "n_params"]
    for c in cols:
        a[f"r_{c}"] = a[c].to_numpy() / plain.loc[a["building"], c].to_numpy()
    a["plain_test_24"] = plain.loc[a["building"], "test_24"].to_numpy()
    out_dir = R15 / "analysis"
    out_dir.mkdir(exist_ok=True)
    a.drop(columns=["file"]).to_csv(out_dir / "pooled_14_15.csv", index=False)
    g = a.groupby(["group", "vent"])
    t = pd.DataFrame(
        {
            "n": g.size(),
            "r_test_15min": g["r_test_0.25"].median(),
            "r_test_1h": g["r_test_1"].median(),
            "r_test_6h": g["r_test_6"].median(),
            "r_test_24h": g["r_test_24"].median(),
            "r_late_24h": g["r_test_late_24"].median(),
            "r_next_24h": g["r_test_next_24"].median(),
            "better_24h": g["r_test_24"].apply(lambda x: (x < 1).mean()),
            "r_core_h": g["r_core_h"].median(),
            "params": g["n_params"].median(),
        }
    )
    ga = a.groupby("group")
    ta = pd.DataFrame(
        {
            "n": ga.size(),
            "r_test_24h": ga["r_test_24"].median(),
            "better_24h": ga["r_test_24"].apply(lambda x: (x < 1).mean()),
            "r_core_h": ga["r_core_h"].median(),
        }
    )
    md = [
        "# Augmented trees, runs 14 + 15 pooled, vs plain run-12 trees (paired)\n",
        "Written by scripts/figures_presentation.py. Finished trees only; median of per-building "
        "ratios aug / plain (test window = 4 weeks after validation; late, next as in run 14). "
        "r_core_h = summed candidate fit time ratio. Run 14: 24 buildings, run 15: 48 more "
        "(aug_* groups) and all 72 (start_rwosc_moves_fourcond).\n",
        "## By group\n",
        to_md(ta),
        "\n## By group and ventilation\n",
        to_md(t),
        "",
    ]
    (out_dir / "pooled_14_15.md").write_text("\n".join(md))
    _POOLED.append(a)
    return a


# %% F3 slide 4: kstep_w vs nll vs kstep by horizon
def f03_kstep_horizon() -> None:
    a = run06_a(R22K)
    fig, axes = new(ncols=2, report=(COL, 5.6 * CM))
    style = {
        "kstep_w": dict(color=TUM, lw=2.6, marker="o", zorder=3),
        "nll": dict(color="black", lw=1.4, marker="s"),
        "kstep": dict(color=GREY, lw=1.4, marker="^", ls="--"),
    }
    for ax, m, ttl in zip(
        axes, ["S3", "M2"], ["single-zone model S3", "multi-zone model M2"], strict=True
    ):
        s = a[a["model"] == m]
        for loss, kw in style.items():
            med = [s.loc[s["loss"] == loss, f"test_rmse_{h}"].median() for h in HOURS]
            ax.plot(list(HOURS.values()), med, label=loss, ms=5, **kw)
        hlabels(ax)
        ax.set_ylabel("RMSE / K")
        ax.set_title(ttl)
        ax.set_ylim(bottom=0)
    axes[1].legend(title="training loss", loc="lower right")
    finish(
        fig,
        "f03_kstep_horizon",
        "Test RMSE by forecast horizon for three training losses",
        "Data: ThermBuild (Raisch et al. 2026), "
        f"{a['path'].nunique()} simulated buildings, run 22k block A, fixed models, "
        "4 training weeks, test window Dec; median over buildings.",
    )


# %% F4 slide 5: move types by step + error along the path
def f04_structure_discovery() -> None:
    T, Mv, Er = struct_1213()
    mv = Mv.groupby(["k", "type"]).size().unstack(fill_value=0).loc[1:10]
    cat = {
        "floor node": mv.filter(items=["floor"]).sum(1),
        "wall / mass node": mv.filter(like="wall").sum(1),
        "direct edge": mv.filter(like="edge").sum(1),
        "solar on mass": mv.filter(items=["solar h"]).sum(1),
        "search stopped": mv["stop"],
    }
    cols = [ORANGE, MID, LIGHT, GREEN, WGREY]
    fig, axes = new(ncols=2, report=(WIDE, 6.2 * CM))
    ax = axes[0]
    bottom = np.zeros(len(mv))
    for (lab, v), c in zip(cat.items(), cols, strict=True):
        ax.bar(mv.index, v, bottom=bottom, color=c, label=lab, width=0.75)
        bottom += v.to_numpy()
    ax.set_xticks(mv.index)
    ax.set_xlabel("forward step k")
    ax.set_ylabel("number of trees at step k")
    ax.set_title("which move the search accepts")
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=1, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=fsz(9))
    g = Er[Er["k"] <= 10].groupby("k")["rel"]
    pe = pd.DataFrame(
        {"rel_24h": g.median(), "rel_24h_p25": g.quantile(0.25), "rel_24h_p75": g.quantile(0.75)}
    )
    ax = axes[1]
    ax.fill_between(
        pe.index,
        pe["rel_24h_p25"],
        pe["rel_24h_p75"],
        color=LIGHT,
        alpha=0.6,
        lw=0,
        label="25-75 % of trees",
    )
    ax.plot(pe.index, pe["rel_24h"], color=TUM, lw=2.4, marker="o", ms=4, label="median")
    lo = pe["rel_24h_p25"].min() - 0.06
    ax.set_ylim(lo, 1.02)
    ax.text(-0.3, lo + 0.012, "n =", ha="right", va="bottom", fontsize=fsz(7), color="#555555")
    for k, n in g.size().items():  # trees still in the search at step k
        if REPORT and k % 2:  # too narrow for every label
            continue
        ax.text(k, lo + 0.012, f"{n}", ha="center", va="bottom", fontsize=fsz(7), color="#555555")
    ax.set_xlabel("accepted forward steps k")
    ax.set_ylabel("24 h RMSE / start-model RMSE")
    ax.set_title("test error along the search path")
    ax.set_xticks(range(0, 11, 2))
    ax.legend(loc="upper right")
    finish(
        fig,
        "f04_structure_discovery",
        "Search path: accepted move types and 24 h error",
        f"Data: {SRC1213.format(n=len(T))}; trees end at different k "
        f"(n = {int(g.size().loc[1])} at k = 1, {int(g.size().loc[10])} at k = 10).",
    )


# %% network drawings (F5, F11)
SHORT = {
    "child1": "child1",
    "child2": "child2",
    "sleep": "sleep",
    "bath": "bath",
    "living": "living",
    "dining": "dining",
    "kitchen": "kitchen",
}


def draw_network(ax: plt.Axes, d: dict, elements: bool = False) -> None:
    net = d["network"]
    nz, nh = net["n_zones"], net["n_hidden"]
    names = [SHORT.get(r.split("_")[-1], r) for r in d["rooms"]]
    heat = net.get("heat") or list(range(nz))
    floors = {h - nz: z for z, h in enumerate(heat) if h >= nz}
    edges = [tuple(e) for e in net["edges"]]
    ang = np.pi / 2 - 2 * np.pi * np.arange(nz) / nz
    pos = {z: np.array([np.cos(a), np.sin(a)]) for z, a in enumerate(ang)}
    used: dict = {}
    for k in range(nh):
        node = nz + k
        rooms = sorted({b if a == node else a for a, b in edges if node in (a, b)} - {-1})
        rooms = [r for r in rooms if r < nz]
        if k in floors:
            rooms = [floors[k]]
        if len(rooms) == 1:
            z = rooms[0]
            n = used.get(z, 0)
            used[z] = n + 1
            a = ang[z] + (0.0 if n == 0 else 0.33 * (1 if n % 2 else -1) * ((n + 1) // 2))
            pos[node] = 1.6 * np.array([np.cos(a), np.sin(a)])
        elif len(rooms) >= 2:
            pos[node] = np.mean([pos[r] for r in rooms[:2]], axis=0) * 0.62
        else:
            pos[node] = np.array([0.0, -0.1 * k])
    for a, b in edges:
        if -1 in (a, b):
            n = a if b == -1 else b
            p = pos[n]
            u = p / (np.linalg.norm(p) + 1e-9)
            if n < nz:  # rotate room stubs away from the radial floor / wall nodes
                c, s_ = np.cos(0.75), np.sin(0.75)
                u = np.array([c * u[0] - s_ * u[1], s_ * u[0] + c * u[1]])
            q = p + (0.55 if n < nz else 0.4) * u
            ax.plot(*zip(p, q, strict=True), color=GREY, ls=(0, (2, 1.5)), lw=1.3, zorder=1)
            ax.plot(*q, marker="o", ms=4.5, mfc="white", mec=GREY, zorder=2)
            continue
        hz = [n for n in (a, b) if n >= nz]
        is_floor = any(n - nz in floors and floors[n - nz] in (a, b) for n in hz)
        if not hz:
            kw = dict(color=TUM, lw=1.5)
        elif is_floor:
            kw = dict(color=ORANGE, lw=2.4)
        else:
            kw = dict(color=MID, lw=1.5)
        ax.plot(*zip(pos[a], pos[b], strict=True), zorder=1, **kw)
    for z in range(nz):
        ax.add_patch(plt.Circle(pos[z], 0.3, fc="white", ec=TUM, lw=2, zorder=3))
        ax.text(*pos[z], names[z], ha="center", va="center", fontsize=fsz(8), zorder=4)
    for k in range(nh):
        c = ORANGE if k in floors else MID
        ax.add_patch(Rectangle(pos[nz + k] - 0.11, 0.22, 0.22, fc=c, ec="white", zorder=3))
    if elements:
        el = [*net.get("disturb", ()), *net.get("augment", ())]
        per: dict = {}
        for e in el:
            kind, z = e.split("@z")
            per.setdefault(int(z), []).append(kind)
        for z, kinds in per.items():
            p = pos[z] + np.array([0.0, -0.45])
            w = 0.1 + 0.085 * len("+".join(kinds))
            ax.add_patch(
                FancyBboxPatch(
                    p - [w / 2, 0.08],
                    w,
                    0.16,
                    boxstyle="round,pad=0.02",
                    fc=GREEN,
                    ec="none",
                    zorder=5,
                )
            )
            ax.text(
                *p,
                "+".join(kinds),
                ha="center",
                va="center",
                fontsize=7.5,
                color="white",
                zorder=6,
                fontweight="bold",
            )
            ax.plot(*zip(p, pos[z], strict=True), color=GREEN, lw=1.2, zorder=1)
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-1.95, 1.95)
    ax.set_aspect("equal")
    ax.axis("off")


def net_legend(fig: plt.Figure, elements: bool = False) -> None:
    from matplotlib.lines import Line2D

    h = [
        Line2D([], [], marker="o", ls="", mfc="white", mec=TUM, mew=2, ms=9, label="room air"),
        Line2D([], [], marker="s", ls="", color=ORANGE, ms=8, label="floor node (heating)"),
        Line2D([], [], marker="s", ls="", color=MID, ms=8, label="wall / mass node"),
        Line2D([], [], color=TUM, lw=1.5, label="room-room coupling"),
        Line2D([], [], color=GREY, ls=(0, (2, 1.5)), lw=1.3, label="to ambient"),
    ]
    if elements:
        h.append(
            Line2D(
                [],
                [],
                marker="s",
                ls="",
                color=GREEN,
                ms=8,
                label="learned daily profile\n(four: gain, cond: airing)",
            )
        )
    fig.legend(handles=h, loc="outside right upper", ncols=1, fontsize=fsz(9))


def f01_net_icon() -> None:
    """Schematic icon for slide 2 (no data statement): one searched network, no labels."""
    d = json.loads(next((R07 / "trees").glob("B_B1_kstep_w_*Use0349*.json")).read_text())
    fig, ax = plt.subplots(figsize=(6 * CM, 6 * CM))
    draw_network(ax, d)
    fig.subplots_adjust(0, 0, 1, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "f01_net_icon.svg", transparent=True)
    fig.savefig(OUT / "f01_net_icon.png", dpi=200, transparent=True)
    plt.close(fig)
    print("wrote f01_net_icon")


def f05_two_searches() -> None:
    fig, axes = new(ncols=2)
    use = "Use0349"
    t = pd.read_csv(R07 / "analysis" / "trees.csv").set_index("tree")
    for ax, v, lab in zip(
        axes, ["B1", "B2"], ["search from full start", "search from single-zone start"], strict=True
    ):
        p = next((R07 / "trees").glob(f"B_{v}_kstep_w_*{use}*.json"))
        d = json.loads(p.read_text())
        draw_network(ax, d)
        r = t.loc[p.stem]
        ax.set_title(
            f"{lab}\n24 h RMSE {r['test_rmse_96']:.2f} K, {int(r['n_params'])} parameters",
            loc="center",
        )
    net_legend(fig)
    finish(
        fig,
        "f05_two_searches",
        "Same building, two searches: equal error, different networks",
        "Data: ThermBuild (Raisch et al. 2026), "
        f"building {use} (5 rooms, mechanical ventilation), run 07 trees B1 / B2, kstep_w, "
        "test window Dec.",
    )


def f11_discovered_structure() -> None:
    a = pooled_augtree()
    c = a[
        (a["group"] == "aug_moves")
        & (a["rooms"] == 5)
        & (a["vent"] == 1)
        & (a["floors"] >= 2)
        & (a["elements"].str.count(",") >= 1)
        & (a["r_test_24"] < 0.9)
    ]
    if c.empty:
        c = a[(a["group"] == "aug_moves") & (a["rooms"] == 5)]
    c = c.sort_values(["edges", "r_test_24"])
    r = c.iloc[0]
    d = json.loads(Path(r["file"]).read_text())
    fig, ax = new((13 * CM, 10.5 * CM))
    draw_network(ax, d, elements=True)
    net_legend(fig, elements=True)
    ax.set_title(
        f"24 h RMSE {r['test_24']:.2f} K (plain search {r['plain_test_24']:.2f} K)",
        loc="center",
        fontsize=10,
    )
    finish(
        fig,
        "f11_discovered_structure",
        "A discovered multi-zone model",
        f"Data: {r['building'].split('_')[1]}, {VLAB[int(r['vent'])]}, run "
        f"{r['run'][-2:]} aug_moves tree.",
    )


# %% F6 slide 7: complexity vs error
def main_trees() -> pd.DataFrame:
    t = pd.read_csv(STRUCT / "trees.csv")
    return t[t["group"].str.startswith("main_")]


_S1213: list = []
R13_CUTOFF = float("inf")  # run 13 finished 2026-10-21: all trees (was 13:30 for the slides)
SRC1213 = (
    "ThermBuild (Raisch et al. 2026) and TwinHouses, {n} buildings, runs 12 + 13 "
    "(kstep_w, middle-way start, 4 training weeks)"
)


def move_type(move: str | None) -> str:
    """'wall z1-z3' -> 'wall z-z', 'floor on z2' -> 'floor', 'solar on h0' -> 'solar h'."""
    if move is None:
        return "stop"
    m = re.sub(r"([zh])\d+", r"\1", move)
    return {"floor on z": "floor", "solar on h": "solar h"}.get(m, m)


def signature(net: dict, nz: int) -> str:
    """Hidden-node motif counts as in analyse_10_structures.py: F W E M O S."""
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


def struct_1213() -> tuple:
    """Finished trees of runs 12 + 13 (one per building, run 12 kept): trees, moves, errors."""
    if _S1213:
        return _S1213[0]
    rows, moves, errs, seen = [], [], [], set()
    for run in (R12, R13):
        for p in sorted((run / "trees").glob("*.json")):
            if run == R13 and p.stat().st_mtime > R13_CUTOFF:
                continue
            d = json.loads(p.read_text())
            bld = Path(d["path"]).stem
            if not d.get("done") or bld in seen:
                continue
            seen.add(bld)
            net, nz = d["network"], d["network"]["n_zones"]
            heat = net.get("heat") or list(range(nz))
            names = [re.sub(r"^room_\d+_", "", r) for r in d["rooms"]]
            vent = int(re.search(r"vent(\d)", bld).group(1))
            n_fwd, sec, after = 0, 0.0, []
            for st in d["steps"]:
                sec += sum(
                    c.get("seconds", 0) + c.get("screen_seconds", 0) for c in st["candidates"]
                )
                if st["phase"] == "forward":
                    mv = st["accepted"]
                    n_fwd += bool(mv)
                    moves.append(
                        {"building": bld, "k": n_fwd if mv else n_fwd + 1, "type": move_type(mv)}
                    )
                after.append((n_fwd, sec))
            pt = d.get("path_tests") or {}
            e = []
            for key, v in pt.items():
                k, c = (0, 0.0) if key == "start" else after[int(key) - 1]
                e.append(
                    {
                        "key": -1 if key == "start" else int(key),
                        "k": k,
                        "core_h": c / 3600,
                        "e": v.get("rmse_96"),
                        "e1": v.get("rmse_1"),
                    }
                )
            if e:
                E = pd.DataFrame(e).sort_values("key").groupby("k").tail(1)
                E["building"], E["vent"] = bld, vent
                errs.append(E)
            rows.append(
                {
                    "building": bld,
                    "run": "13" if run == R13 else "12",
                    "signature": signature(net, nz),
                    "vent": vent,
                    "rooms": nz,
                    "room_names": names,
                    "floor_rooms": [names[heat.index(h)] for h in heat if h >= nz],
                    "n_params": d.get("n_params"),
                    "floors": sum(h >= nz for h in heat),
                    "length": n_fwd,
                    "core_h": sec / 3600,
                    "start_24h": (pt.get("start") or {}).get("rmse_96"),
                    "test_15min": (d.get("test") or {}).get("rmse_1"),
                    "test_24h": (d.get("test") or {}).get("rmse_96"),
                }
            )
    T, Mv, Er = pd.DataFrame(rows), pd.DataFrame(moves), pd.concat(errs, ignore_index=True)
    first = Er[Er["k"] == 0].set_index("building")
    last = Er.sort_values("k").groupby("building").tail(1).set_index("building")
    Er["rel"] = Er["e"] / Er["building"].map(first["e"])
    Er["rel1"] = Er["e1"] / Er["building"].map(first["e1"])
    Er["share"] = (Er["building"].map(first["e"]) - Er["e"]) / Er["building"].map(
        first["e"] - last["e"]
    )
    Er["cshare"] = Er["core_h"] / Er["building"].map(last["core_h"])
    _S1213.append((T, Mv, Er))
    return T, Mv, Er


def struct_1213_report() -> None:
    """Print the numbers quoted on the slides (runs 12 + 13)."""
    T, Mv, Er = struct_1213()
    sp = lambda a, b: a.rank().corr(b.rank())  # noqa: E731
    print(f"S1213 buildings {len(T)}")
    vc = T["signature"].value_counts()
    print(f"S1213 signatures {len(vc)} distinct, {(vc == 1).sum()} unique")
    print(f"S1213 pooled rho params {sp(T['n_params'], T['test_24h']):+.2f}")
    print(
        f"S1213 median core-h run 12 {T[T['run'] == '12']['core_h'].median():.2f}, "
        f"run 13 {T[T['run'] != '12']['core_h'].median():.2f}"
    )
    for v in (0, 1):
        s = T[T["vent"] == v]
        print(
            f"S1213 vent {v}: n {len(s)}, 15min {s['test_15min'].median():.3f}, 24h "
            f"{s['test_24h'].median():.3f}, length {s['length'].median():.0f}, final/start "
            f"{(s['test_24h'] / s['start_24h']).median():.3f}, "
            f"rho params {sp(s['n_params'], s['test_24h']):+.2f}, "
            f"rho length {sp(s['length'], s['test_24h']):+.2f}, "
            f"rho floors {sp(s['floors'], s['test_24h']):+.2f}"
        )
    f1 = Mv[Mv["k"] == 1]
    print(f"S1213 first move floor {(f1['type'] == 'floor').mean():.3f} of {len(f1)}")
    print(
        f"S1213 trees with floor {(T['floors'] > 0).sum()} of {len(T)}, "
        f"median floors {T['floors'].median():.0f}"
    )
    print(
        f"S1213 rho length vs core_h {sp(T['length'], T['core_h']):.2f}, "
        f"rho rooms vs length {sp(T['rooms'], T['length']):+.2f}"
    )
    print(
        f"S1213 median core-h {T['core_h'].median():.2f}; "
        f"worse at end {(T['test_24h'] > T['start_24h']).sum()} of {len(T)}"
    )
    g = Er[
        Er["share"].notna()
        & (
            Er["building"].map(
                T.set_index("building")["test_24h"] < T.set_index("building")["start_24h"]
            )
        )
    ]
    for q in (0.5, 0.9):
        h = g[g["share"] >= q].sort_values("k").groupby("building").head(1)
        print(
            f"S1213 {q:.0%} of gain: median k {h['k'].median():.0f}, "
            f"compute share {h['cshare'].median():.2f}"
        )
    d = Er.sort_values("k").groupby("building")["rel"].diff()
    w = (d > 0).groupby(Er["k"]).mean()
    print("S1213 share of steps worse at 24 h, k 1-8: " + ", ".join(f"{x:.2f}" for x in w.loc[1:8]))
    mv = Mv[Mv["type"] != "stop"]
    print(
        "S1213 floor share among accepted moves by k 1-6: "
        + ", ".join(f"{(mv[mv['k'] == k]['type'] == 'floor').mean():.2f}" for k in range(1, 7))
    )
    for r in ("living", "child1", "bath", "child2", "sleep", "kitchen", "dining"):
        has = T[T["room_names"].map(lambda x, r=r: r in x)]
        print(
            f"S1213 floor in {r}: {has['floor_rooms'].map(lambda x, r=r: r in x).mean():.2f} "
            f"(n {len(has)})"
        )
    m = T[T["vent"] == 1]
    print(
        "S1213 mech by rooms 5/6/7 24h: "
        + ", ".join(f"{m[m['rooms'] == k]['test_24h'].median():.2f}" for k in (5, 6, 7))
    )


def f06_complexity_vs_error() -> None:
    t = struct_1213()[0]
    fig, (ax, bx) = new(
        ncols=2, report=(WIDE, 6.5 * CM), gridspec_kw={"width_ratios": [5, 1.1]}, sharey=True
    )
    for v in (1, 0):
        s = t[t["vent"] == v]
        rho = s["n_params"].rank().corr(s["test_24h"].rank())
        ax.scatter(
            s["n_params"],
            s["test_24h"],
            s=12 + 9 * s["floors"],
            color=VENT[v],
            alpha=0.65,
            ec="white",
            lw=0.4,
            label=f"{VLAB[v]} (n = {len(s)}, Spearman ρ = {rho:+.2f})",
        )
    ax.set_xlabel("number of model parameters")
    ax.set_ylabel("24 h RMSE / K")
    ax.set_ylim(0, 2.6)  # headroom for the legends above the natural-ventilation cloud
    leg = ax.legend(loc="upper left")
    for f in (1, 3, 5):
        ax.scatter([], [], s=12 + 9 * f, color=GREY, label=f"{f} floor nodes")
    h, lab = ax.get_legend_handles_labels()
    ax.add_artist(leg)
    ax.legend(h[2:], lab[2:], loc="upper right", title="marker size")
    data = [t.loc[t["vent"] == v, "test_24h"] for v in (1, 0)]
    b = bx.boxplot(data, widths=0.6, patch_artist=True, showfliers=False)
    for p, v in zip(b["boxes"], (1, 0), strict=True):
        p.set(facecolor=VENT[v], alpha=0.7)
    for m in b["medians"]:
        m.set(color="black")
    bx.set_xticks([1, 2], ["mech.", "natural"])
    bx.set_title("by ventilation", fontsize=fsz(10))
    finish(
        fig,
        "f06_complexity_vs_error",
        "Model size vs 24 h error: ventilation decides, not size",
        f"Data: {SRC1213.format(n=len(t))}, test window; ρ within ventilation class; "
        f"{(t['test_24h'] > 2.6).sum()} tree(s) above 2.6 K not shown.",
    )


# %% F7 slide 8 and B9: season matrix
SEASONS = ["winter", "spring", "summer", "autumn"]


def season_heat(ax: plt.Axes, s: pd.DataFrame, cbar: bool = True) -> None:
    rows = [*SEASONS, "year"]
    m = s.groupby(["fit", "test"])["rmse_96"].median().unstack().loc[rows, SEASONS]
    im = ax.imshow(m.to_numpy(), cmap=BLUES, norm=LogNorm(0.35, 3.0), aspect="auto")
    for i in range(len(rows)):
        for j in range(4):
            v = m.iloc[i, j]
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=7.5 if REPORT else 11,  # report: column width
                color="white" if v > 0.95 else "black",
            )
        if i < 4:
            ax.add_patch(Rectangle((i - 0.47, i - 0.47), 0.94, 0.94, fill=False, ec="black", lw=2))
    ax.axhline(3.5, color="white", lw=4)
    ax.set_xticks(range(4), SEASONS)
    ax.set_yticks(
        range(5),
        [
            "4 weeks winter",
            "4 weeks spring",
            "4 weeks summer",
            "4 weeks autumn\n(search window)",
            "one year",
        ],
    )
    ax.set_xlabel("test season")
    ax.set_ylabel("training data")
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if cbar:
        cb = plt.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
        cb.set_label("24 h RMSE / K")
        cb.set_ticks([0.4, 0.6, 1, 2, 3], labels=["0.4", "0.6", "1", "2", "3"])
        cb.minorticks_off()


def f07_season_matrix() -> None:
    s = pd.read_csv(R12 / "analysis" / "yearfit" / "scores.csv")
    fig, ax = new((17 * CM, 10 * CM), report=(COL, 6.6 * CM))
    season_heat(ax, s)
    finish(
        fig,
        "f07_season_matrix",
        "24 h error by training season and test season",
        "Data: ThermBuild (Raisch et al. 2026), "
        f"{s['tree'].nunique()} simulated buildings, run 12 final structures refitted "
        "(kstep_w); median over buildings; year fit with the four test windows masked.",
    )


def b09_season_by_vent() -> None:
    s = pd.read_csv(R12 / "analysis" / "yearfit" / "scores.csv")
    fig, axes = new(ncols=2)
    for ax, v in zip(axes, (1, 0), strict=True):
        sv = s[s["vent"] == v]
        season_heat(ax, sv, cbar=v == 0)
        ax.set_title(f"{VLAB[v]} (n = {sv['tree'].nunique()})")
        if v == 0:
            ax.set_ylabel("")
            ax.set_yticklabels([])
    finish(
        fig,
        "b09_season_by_vent",
        "Season matrix by ventilation type, 24 h RMSE",
        "Data: run 12, 71 simulated buildings, final structures refitted per season (kstep_w); "
        "median over buildings.",
    )


# %% F9 slide 9: augmentation overview
def fixed_aug_ratios() -> pd.DataFrame:
    r = pd.read_csv(R12 / "analysis" / "augment" / "results.csv")
    r = r[r["window"] == "test"]
    base = r[r["variant"] == "base"].set_index("building")
    r = r[r["building"].isin(base.index)].copy()
    r["r24"] = r["rmse_96"].to_numpy() / base.loc[r["building"], "rmse_96"].to_numpy()
    r["rsec"] = r["seconds"].to_numpy() / base.loc[r["building"], "seconds"].to_numpy()
    return r


def f09_augmentation() -> None:
    a = pooled_augtree()
    fx = fixed_aug_ratios()
    orc = keyed(
        md_table(R09 / "analysis" / "residuals" / "tables.md", "R2 oracle / refit RMSE ratio")
    )
    rows = []  # label, kind, {vent: (ratio, n, cost)}
    rows.append(
        (
            "oracle: true gains (+ windows)",
            "oracle",
            {
                1: (orc.loc[[(1, "ihs", "test")], "24h"].iloc[0], 12, "true inputs"),
                0: (orc.loc[[(0, "ihs_win", "test")], "24h"].iloc[0], 12, "true inputs"),
            },
        )
    )
    for lab, var, kind in [
        ("post-hoc error correction (ridge)", "base+ridge", "posthoc"),
        ("after the search: daily profile (four)", "four", "fixed"),
        ("after the search: best elements (rw+osc+cond)", "rw_osc_cond", "fixed"),
    ]:
        d = {}
        for v in (1, 0):
            s = fx[(fx["variant"] == var) & (fx["vent"] == v)]
            cost = "≈1×" if kind == "posthoc" else f"{s['rsec'].median():.1f}× fit time"
            d[v] = (s["r24"].median(), s["building"].nunique(), cost)
        rows.append((lab, kind, d))
    for lab, g in [
        ("in the search: elements as moves", "aug_moves"),
        ("in the search: elements from the start", "aug_start"),
    ]:
        d = {}
        for v in (1, 0):
            s = a[(a["group"] == g) & (a["vent"] == v)]
            d[v] = (s["r_test_24"].median(), len(s), f"{s['r_core_h'].median():.1f}× compute")
        rows.append((lab, "search", d))
    color = {"oracle": "white", "posthoc": LIGHT, "fixed": MID, "search": TUM}
    fig, axes = new(ncols=2, sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, v in zip(axes, (1, 0), strict=True):
        for yi, (_lab, kind, d) in zip(y, rows, strict=True):
            r, n, cost = d[v]
            ax.barh(
                yi,
                1 - r,
                left=r,
                color=color[kind],
                ec=GREY if kind == "oracle" else "none",
                hatch="//" if kind == "oracle" else None,
                height=0.62,
            )
            ax.text(
                r - 0.01, yi, f"{r:.2f}", ha="right", va="center", fontsize=9.5, fontweight="bold"
            )
            ax.text(1.01, yi, f"n = {n}, {cost}", ha="left", va="center", fontsize=8, color="#444")
        ax.axvline(1, color="black", lw=1)
        ax.set_xlim(0.45, 1.36)
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_xlabel("24 h RMSE / RMSE of the plain model")
        ax.set_title(VLAB[v])
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [r[0] for r in rows])
    finish(
        fig,
        "f09_augmentation",
        "Unknown inputs: elements added after the search match those added inside it",
        "Data: ThermBuild (Raisch et al. 2026), "
        "test window, median of paired per-building ratios. Oracle: 12 buildings (run 09); "
        "post-hoc and fixed: 71 (run 12); in the search: runs 14 + 15 pooled (72 buildings).",
    )


# %% F12, F13 (report only): final run 23, 12 vs 4 training weeks, with and without elements
def run23_ratios() -> pd.DataFrame:
    """Per-building ratios of runs 23 + 26 (432 buildings, analyse_23_final.py trees.csv):
    rows building x pair x window."""
    t = pd.read_csv(R2326 / "trees.csv")
    g = {k: v.set_index("building") for k, v in t.groupby("group")}
    rows = []
    for a, b in (("12w", "4w"), ("12w+aug", "4w")):
        idx = g[a].index.intersection(g[b].index)
        for w in ("test", "late", "next", "mean"):
            for m in ("kstep_w", "15min", "1h", "6h", "24h"):
                r = g[a].loc[idx, f"{m}@{w}"] / g[b].loc[idx, f"{m}@{w}"]
                rows.append(
                    pd.DataFrame(
                        {
                            "pair": f"{a} / {b}",
                            "window": w,
                            "metric": m,
                            "r": r.to_numpy(),
                            "vent": g[a].loc[idx, "vent"].to_numpy(),
                        }  # fmt: skip
                    )
                )
    return pd.concat(rows, ignore_index=True)


def median_ci(r: np.ndarray, rng: np.random.Generator, n_boot: int = 2000) -> tuple:
    """Median and bootstrap 95 % CI of the median (as in analyse_23_final.py)."""
    boot = np.median(rng.choice(r, (n_boot, len(r))), axis=1)
    return np.median(r), np.quantile(boot, 0.025), np.quantile(boot, 0.975)


def f12_final_protocol() -> None:
    R = run23_ratios()
    rng = np.random.default_rng(0)
    hz = {"15min": 0.25, "1h": 1, "6h": 6, "24h": 24}
    style = {
        "12w / 4w": dict(color=MID, ls="--", marker="s", label="12 weeks, plain"),
        "12w+aug / 4w": dict(color=TUM, ls="-", marker="o", lw=2.2, label="12 weeks + elements"),
    }
    wins = {"test": "test (same season)", "late": "late (+4 weeks)", "next": "next year"}
    fig, axes = new(
        (23 * CM, 13 * CM), report=(WIDE, 9 * CM), nrows=2, ncols=3, sharex=True, sharey=True
    )
    for i, v in enumerate((1, 0)):
        for j, (w, wl) in enumerate(wins.items()):
            ax = axes[i, j]
            for pair, kw in style.items():
                s = R[(R["pair"] == pair) & (R["window"] == w) & (R["vent"] == v)]
                st = [median_ci(s.loc[s["metric"] == m, "r"].to_numpy(), rng) for m in hz]
                x = np.array(list(hz.values())) * (0.93 if "aug" not in pair else 1.07)
                med, lo, hi = (np.array(c) for c in zip(*st, strict=True))
                ax.errorbar(x, med, yerr=[med - lo, hi - med], ms=4.5, capsize=2.5, **kw)
            ax.axhline(1, color="black", lw=1)
            ax.set_xscale("log")
            ax.set_xticks(list(hz.values()), ["0.25", "1", "6", "24"])
            ax.minorticks_off()
            if i == 0:
                ax.set_title(wl)
            if i == 1:
                ax.set_xlabel("forecast horizon / h")
            if j == 0:
                ax.set_ylabel(f"{VLAB[v]}\nRMSE / 4-week RMSE", fontsize=fsz(10))
    axes[0, 2].legend(loc="lower right", fontsize=fsz(8.5))
    n = R[(R["pair"] == "12w / 4w") & (R["window"] == "test") & (R["metric"] == "24h")]
    finish(
        fig,
        "f12_final_protocol",
        "Final protocol: 12 training weeks, with elements, vs the 4-week search",
        "Data: ThermBuild (Raisch et al. 2026), run 23, "
        f"{len(n)} paired simulated buildings ({(n['vent'] == 1).sum()} mechanical, "
        f"{(n['vent'] == 0).sum()} natural ventilation); median of per-building ratios to the "
        "4-week plain tree, bootstrap 95 % CI of the median.",
    )


def f13_pick() -> tuple:
    """Building for f13: mechanical, 5 rooms, 24 h test error of the 4- and 12-week plain trees
    within 3 %, edge Jaccard closest to the run 23 median (0.55). Returns (b, d4, d12, jaccard)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import analyse_22_year as yr

    t = pd.read_csv(R23A / "trees.csv")
    g = {k: v.set_index("building") for k, v in t.groupby("group")}
    c = g["4w"].join(g["12w"], lsuffix="_4", rsuffix="_12", how="inner")
    c["r24"] = c["24h@test_12"] / c["24h@test_4"]
    c = c[(c["vent_4"] == 1) & (c["r24"].sub(1).abs() < 0.03)]
    files = {}
    for b in c.index:
        f4 = [
            *(R12 / "trees").glob(f"B_fin_*_{b}.json"),
            *(R13 / "trees").glob(f"B_fin_*_{b}.json"),
        ]
        f12 = R23 / "trees" / f"B_w12_plain_kstep_w_{b}.json"
        d4, d12 = json.loads(f4[0].read_text()), json.loads(f12.read_text())
        if len(d4["rooms"]) == 5:
            files[b] = (d4, d12, yr.jaccard(yr.signature(d4), yr.signature(d12)))
    jac = pd.Series({b: v[2] for b, v in files.items()})
    b = (jac - 0.55).abs().sort_values().index[0]  # run 23 median Jaccard 4w vs 12w: 0.55
    return (b, *files[b])


def f13_two_lengths() -> None:
    """One building, 4-week and 12-week plain trees: about equal test error, different networks."""
    b, d4, d12, jb = f13_pick()
    fig, axes = new(ncols=2, report=(WIDE, 7 * CM))
    for ax, d, lab in zip(axes, (d4, d12), ("4 training weeks", "12 training weeks"), strict=True):
        draw_network(ax, d)
        sep = "\n" if REPORT else ", "
        ax.set_title(
            f"{lab}\n24 h RMSE test {d['test']['rmse_96']:.2f} K, late "
            f"{d['test_late']['rmse_96']:.2f} K{sep}{d['n_params']} parameters",
            loc="center",
        )
    net_legend(fig)
    finish(
        fig,
        "f13_two_lengths",
        "Same building, two training lengths: equal test error, different networks",
        f"Data: ThermBuild (Raisch et al. 2026), building {b.split('_')[1]} (5 rooms, mechanical "
        f"ventilation), run 23 plain trees (4 w: runs 12 / 13); edge Jaccard {jb:.2f} "
        "(run 23 median 0.55).",
    )


# %% F10 slide 10: NEST vs PCNN
PAPER_H = [1, 6, 12, 24, 48, 72]
PAPER = {  # Di Natale et al. 2022, Tab. 2 and Fig. 9 (seed mean read off, +-0.02 K)
    "paper RC 2R1C (one-step fit)": ([0.19, 0.58, 0.78, 0.93, 1.30, 1.48], GREY, "--", "D"),
    "paper PCNN, best seed": ([0.31, 0.55, 0.66, 0.77, 0.88, 0.88], ORANGE, "--", "v"),
    "paper PCNN, 6-seed mean": ([0.43, 0.60, 0.73, 0.82, 0.91, 0.90], ORANGE, ":", "^"),
}


def f10_nest() -> None:
    s = pd.read_csv(NEST / "scores.csv")
    s = s[(s["room"] == 274) & (s["mode"] == "hist") & (s["season"] == "pooled") & (s["h"] <= 288)]
    ours = {
        "ours: 1-zone TiTe + neighbour, kstep_w (9 parameters)": ("1-zone TiTe+nbr kstep_w", TUM),
        "ours: 2 bedrooms + measured living room, search with daily heat-profile and ventilation moves (30 parameters)": (
            "nbr aug",
            GREEN,
        ),
    }
    fig, ax = new(report=(COL, 8.5 * CM))
    for lab, (m, c) in ours.items():
        x = s[s["model"] == m].sort_values("h")
        ax.plot(x["h"] / 4, x["mae"], color=c, lw=2.6, label=lab, zorder=3)
    for lab, (v, c, ls, mk) in PAPER.items():
        ax.plot(PAPER_H, v, color=c, ls=ls, marker=mk, ms=5, lw=1.4, label=lab)
    ax.set_xlabel("forecast horizon / h")
    ax.set_ylabel("MAE / K")
    ax.set_xticks([1, 6, 12, 24, 48, 72])
    ax.set_xlim(0, 74)
    ax.set_ylim(0, 1.75)
    if REPORT:  # column width: legend below the axes, long labels wrapped
        h, lab = ax.get_legend_handles_labels()
        fig.legend(h, [textwrap.fill(s, 60) for s in lab], loc="outside lower center")
    else:
        ax.legend(loc="upper left", fontsize=fsz(9))
    finish(
        fig,
        "f10_nest",
        "NEST/UMAR bedroom 274: MAE by forecast horizon vs Di Natale et al. (2022)",
        "Data: public NEST/UMAR data, paper's split, 1893 three-day validation sequences, both "
        "seasons; measured neighbour room as input (as in the paper). "
        "Paper values taken from the paper (Tab. 2, Figs. 9 / 11), not re-run.",
    )


# %% B1: multi-zone vs single-zone
def b01_single_vs_multi() -> None:
    tz = R12 / "analysis" / "single_zone" / "tables.md"
    house = md_table(tz, "test, house, all")["24 h"]
    room = md_table(tz, "test, room, all")["24 h"]
    delta = md_table(tz, "test, delta, all")["24 h"]
    groups = {
        "house mean": [
            ("multi-zone\n(mean of rooms)", house["multi-zone"], TUM),
            ("single-zone,\nkstep_w selection", house["sel_val"], MID),
            ("single-zone,\nLR selection", house["sel_lr"], GREY),
        ],
        "per room": [
            ("multi-zone", room["multi-zone"], TUM),
            ("single-zone\n+ room offset", delta["sel_val"], MID),
            ("single-zone house\nforecast per room", room["sel_val"], GREY),
        ],
    }
    fig, axes = new(ncols=2, sharey=True)
    for ax, (g, bars) in zip(axes, groups.items(), strict=True):
        for i, (_lab, v, c) in enumerate(bars):
            ax.bar(i, v, color=c, width=0.7)
            ax.text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=10)
        ax.set_xticks(range(3), [b[0] for b in bars], fontsize=9)
        ax.set_title(g)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("24 h RMSE / K")
    finish(
        fig,
        "b01_single_vs_multi",
        "Multi-zone vs single-zone models at 24 h",
        "Data: 71 simulated buildings, run 12, test window; single-zone = Bacher ladder "
        "(Ti ... TiTmTeThTsAeRia), total heat; median over buildings.",
    )


# %% B2: fixed models, all 5 model types
def b02_fixed_models() -> None:
    a = run06_a()
    models = ["S1", "S2", "S3", "M1", "M2"]
    fig, axes = new(ncols=2, sharey=True)
    for ax, h, lab in zip(axes, (1, 96), ("15 min", "24 h"), strict=True):
        for j, (loss, c) in enumerate([("nll", "black"), ("kstep", GREY)]):
            vals = []
            for m in models:
                p = a[a["model"] == m].pivot_table(
                    index="path", columns="loss", values=f"test_rmse_{h}"
                )
                vals.append((p[loss] / p["kstep_w"]).median())
            x = np.arange(5) + (j - 0.5) * 0.36
            ax.bar(x, vals, width=0.34, color=c, label=f"{loss} / kstep_w")
        ax.axhline(1, color=TUM, lw=2)
        ax.set_xticks(range(5), models)
        ax.set_title(f"horizon {lab}")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("RMSE ratio to kstep_w")
    axes[1].legend(loc="upper left")
    axes[1].set_ylim(0, 2.6)
    finish(
        fig,
        "b02_fixed_models",
        "Fixed models: loss ratio to kstep_w at 15 min and 24 h",
        "Data: 45 simulated buildings, run 06 block A; S1-S3 single-zone, M1-M2 multi-zone; "
        "median of paired per-building ratios (> 1: kstep_w better).",
    )


# %% B3: LR vs kstep_w selection
def b03_lr_vs_val() -> None:
    tz = R12 / "analysis" / "single_zone" / "tables.md"
    fig, axes = new(ncols=2, gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    for j, (key, lab, c) in enumerate(
        [("lr", "LR test", GREY), ("val", "kstep_w on validation", TUM)]
    ):
        t = md_table(tz, f"Selected model ({key})")
        n = pd.Series([len(re.findall(r"T[a-z]", i)) for i in t.index], index=t.index)
        cnt = t.sum(1).groupby(n).sum().reindex(range(1, 7), fill_value=0)
        ax.bar(cnt.index + (j - 0.5) * 0.38, cnt, width=0.36, color=c, label=lab)
    ax.set_xlabel("number of states of the selected model")
    ax.set_ylabel("buildings")
    ax.legend(title="selection by")
    ax.grid(axis="x", visible=False)
    house = md_table(tz, "test, house, all")
    ax = axes[1]
    for j, (row, c) in enumerate([("sel_lr", GREY), ("sel_val", TUM)]):
        v = house.loc[row, ["15 min", "24 h"]].to_numpy()
        ax.bar(np.arange(2) + (j - 0.5) * 0.38, v, width=0.36, color=c)
        for i, x in enumerate(v):
            ax.text(i + (j - 0.5) * 0.38, x + 0.01, f"{x:.3f}", ha="center", fontsize=9)
    ax.set_xticks([0, 1], ["15 min", "24 h"])
    ax.set_xlabel("forecast horizon")
    ax.set_ylabel("house-mean RMSE / K")
    ax.grid(axis="x", visible=False)
    finish(
        fig,
        "b03_lr_vs_val",
        "Single-zone ladder: LR test vs kstep_w selection",
        "Data: 71 simulated buildings, run 12, test window; median over buildings.",
    )


# %% B4: full vs single-zone start vs middle way
def b04_start_variants() -> None:
    t = pd.read_csv(R07 / "analysis" / "trees.csv")
    t = t[(t["loss"] == "kstep_w") & (~t["real"])]
    p = t.pivot_table(index="Use", columns="variant", values=["test_rmse_96", "n_params"]).dropna()
    st = pd.read_csv(STRUCT / "trees.csv")
    mid = st[(st["run"] == 8) & (st["group"] == "mid")].copy()
    mid["Use"] = mid["Use"].astype(int)
    mid = mid.set_index("Use")
    fig, axes = new(ncols=2)
    y = np.arange(len(p))
    for ax, col, mcol, lab in zip(
        axes,
        ["test_rmse_96", "n_params"],
        ["test_24h", "n_params"],
        ["24 h RMSE / K", "number of parameters"],
        strict=True,
    ):
        for i, u in enumerate(p.index):
            ax.plot(
                [p.loc[u, (col, "B1")], p.loc[u, (col, "B2")]], [i, i], color=WGREY, lw=2, zorder=1
            )
        ax.scatter(p[(col, "B1")], y, color=TUM, label="full start", zorder=3, s=40)
        ax.scatter(p[(col, "B2")], y, color=ORANGE, label="single-zone start", zorder=3, s=40)
        m = mid.reindex(p.index)[mcol]
        ax.scatter(m, y, color=GREEN, marker="D", label="middle way (run 08)", zorder=4, s=30)
        ax.set_yticks(y, [f"Use{u:04d}" for u in p.index], fontsize=9)
        ax.set_xlabel(lab)
    axes[0].legend(loc="lower right", fontsize=8.5)
    finish(
        fig,
        "b04_start_variants",
        "Start model of the search: full, single-zone, middle way",
        f"Data: {len(p)} simulated buildings with both searches, runs 07 (B1, B2) and 08 "
        "(middle way), "
        "kstep_w, test window Dec (pre Qd fix).",
    )


# %% B5: where the floors go
def b05_floor_rooms() -> None:
    t = md_table(STRUCT / "tables.md", "Room types: share of trees").sort_values("floor")
    fig, ax = new((16 * CM, 8.5 * CM))
    ax.barh(t.index, t["floor"] * 100, color=ORANGE, height=0.6)
    for i, (r, v) in enumerate(t["floor"].items()):
        ax.text(
            v * 100 + 1,
            i,
            f"{v * 100:.0f} % (n = {int(t.loc[r, 'trees'])})",
            va="center",
            fontsize=9,
        )
    ax.set_xlabel("trees with a floor node in this room / %")
    ax.set_xlim(0, 80)
    ax.grid(axis="y", visible=False)
    finish(
        fig,
        "b05_floor_rooms",
        "Where the search places floor nodes",
        "Data: 216 trees (runs 09 + 10), share of trees that have the room.",
    )


# %% B5: tree length, gain and cost
def b05_tree_length() -> None:
    t = struct_1213()[0]
    fig, axes = new(ncols=2)
    ax = axes[0]
    ks = np.arange(t["length"].min(), t["length"].max() + 1)
    for j, v in enumerate((1, 0)):
        c = t.loc[t["vent"] == v, "length"].value_counts().reindex(ks, fill_value=0)
        ax.bar(
            ks + (j - 0.5) * 0.4,
            c,
            width=0.38,
            color=VENT[v],
            label=f"{VLAB[v]} (median {t.loc[t['vent'] == v, 'length'].median():.0f})",
        )
    ax.set_xticks(ks[::2])
    ax.set_xlabel("tree length / accepted steps")
    ax.set_ylabel("trees")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    for v in (1, 0):
        s = t[t["vent"] == v]
        ax.scatter(s["length"], s["core_h"], s=16, color=VENT[v], alpha=0.6)
    rho = t["length"].rank().corr(t["core_h"].rank())
    ax.set_yscale("log")
    ax.set_xlabel("tree length / accepted steps")
    ax.set_ylabel("compute / core-h")
    ax.text(0.03, 0.95, f"Spearman ρ = {rho:.2f}", transform=ax.transAxes, va="top")
    finish(
        fig,
        "b05_tree_length",
        "Tree length by ventilation type and its compute cost",
        f"Data: {SRC1213.format(n=len(t))}.",
    )


# %% B6: real TwinHouses
def b06_real_houses() -> None:
    t = pd.read_csv(R07 / "analysis" / "trees.csv")
    t = t[t["loss"] == "kstep_w"]
    sim = t[(~t["real"]) & (t["vent"] == 1)]
    real = t[t["real"]]
    fig, axes = new(ncols=3)
    rng = np.random.default_rng(0)
    for ax, col, lab in zip(
        axes,
        ["test_rmse_1", "test_rmse_96", "n_floor"],
        ["15 min RMSE / K", "24 h RMSE / K", "floor nodes"],
        strict=True,
    ):
        ax.scatter(
            rng.uniform(-0.15, 0.15, len(sim)),
            sim[col],
            color=LIGHT,
            s=25,
            label="simulated, mech. vent.",
        )
        for v, mk in (("B1", "o"), ("B2", "s")):
            r = real[real["variant"] == v]
            ax.scatter(
                np.full(len(r), 1.0),
                r[col],
                color=ORANGE,
                marker=mk,
                s=45,
                label=f"real TwinHouses, {'full' if v == 'B1' else 'single-zone'} start",
            )
        ax.set_xticks([0, 1], ["sim", "real"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylabel(lab)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", fontsize=8)
    finish(
        fig,
        "b06_real_houses",
        "Real TwinHouses vs simulated buildings (mechanical ventilation)",
        f"Data: run 07 trees (kstep_w), {sim['Use'].nunique()} simulated vent-1 buildings, real "
        "houses Use1001 / Use1002 with valve-split heat proxy.",
    )


# %% B7: 24 h error by floor count per vent
def b07_floors_box() -> None:
    t = main_trees()
    fig, ax = new((18 * CM, 9 * CM))
    ks = sorted(t["floors"].unique())
    for j, v in enumerate((1, 0)):
        data = [t.loc[(t["vent"] == v) & (t["floors"] == k), "test_24h"] for k in ks]
        pos = np.arange(len(ks)) + (j - 0.5) * 0.36
        b = ax.boxplot(data, positions=pos, widths=0.32, patch_artist=True, showfliers=False)
        for p in b["boxes"]:
            p.set(facecolor=VENT[v], alpha=0.75)
        for m in b["medians"]:
            m.set(color="black")
        ax.plot([], [], color=VENT[v], lw=8, label=VLAB[v])
    ax.set_xticks(range(len(ks)), [str(k) for k in ks])
    ax.set_xlabel("floor nodes in the final model")
    ax.set_ylabel("24 h RMSE / K")
    ax.legend()
    finish(
        fig,
        "b07_floors_box",
        "24 h error by number of floor nodes",
        "Data: 216 trees (runs 09 + 10), test window Dec.",
    )


# %% B10: learning curve of fixed models
def b10_learning_curve() -> None:
    d = pd.read_csv(R06 / "jobs.csv")
    c = d[(d["block"] == "C") & (d["loss"] == "kstep_w") & (d["Use"] < 1000)].copy()
    c["weeks"] = c["train"].map(lambda s: round((38400 - ast.literal_eval(s)[0]) / 672))
    fig, ax = new((18 * CM, 9 * CM))
    for m, col in zip(["S1", "S3", "M2"], [GREY, TUM, ORANGE], strict=True):
        g = c[c["model"] == m].groupby("weeks")["test_rmse_96"].median()
        ax.plot(g.index, g.values, marker="o", color=col, lw=2, label=m)
    ax.set_xscale("log")
    ax.set_xticks([2, 4, 8, 16, 52], ["2", "4", "8", "16", "52"])
    ax.minorticks_off()
    ax.set_xlabel("training length / weeks (ending before the test window)")
    ax.set_ylabel("24 h RMSE / K")
    ax.legend(title="model")
    finish(
        fig,
        "b10_learning_curve",
        "Learning curve of fixed models (kstep_w)",
        f"Data: {c['Use'].nunique()} simulated buildings, run 06 block C, test window Dec; median.",
    )


# %% B13: elements on fixed structures by horizon
def b13_elements_fixed() -> None:
    t = keyed(md_table(R12 / "analysis" / "augment" / "tables.md", "Median of RMSE / base RMSE"))
    show = {"four": MID, "rw_osc_cond": TUM, "base+ridge": GREY, "best+ridge": "black"}
    fig, axes = new(ncols=2, sharey=True)
    for ax, v in zip(axes, (1, 0), strict=True):
        for var, c in show.items():
            ax.plot(
                list(HOURS.values()),
                t.loc[[(v, var)]].iloc[0].to_numpy(),
                marker="o",
                color=c,
                lw=2,
                label=var,
            )
        ax.axhline(1, color="black", lw=0.8)
        hlabels(ax)
        ax.set_title(VLAB[v])
    axes[0].set_ylabel("RMSE / RMSE of the plain model")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right upper")
    finish(
        fig,
        "b13_elements_fixed",
        "Augmentation elements on fixed structures, by horizon",
        "Data: 71 simulated buildings, run 12 structures refitted (kstep_w); mean over "
        "test / late / "
        "next windows; median of paired ratios. ridge = post-hoc error correction.",
    )


# %% B14: in-search augmentation, cost vs accuracy
def b14_insearch_cost() -> None:
    a = pooled_augtree()
    groups = {
        "aug_moves": TUM,
        "aug_start": MID,
        "aug_start_cond": GREEN,
        "start_rwosc_moves_fourcond": ORANGE,
    }
    fig, ax = new()
    for g, c in groups.items():
        s = a[a["group"] == g]
        ax.scatter(
            s["r_core_h"],
            s["r_test_24"],
            s=18,
            color=c,
            alpha=0.7,
            label=f"{g} (n = {len(s)}, median {s['r_test_24'].median():.2f})",
        )
    ax.axhline(1, color="black", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("compute ratio augmented / plain search (core-h)")
    ax.set_ylabel("24 h RMSE ratio augmented / plain")
    ax.legend(loc="upper right", fontsize=8.5)
    finish(
        fig,
        "b14_insearch_cost",
        "Augmentation inside the search: accuracy vs compute",
        "Data: runs 14 + 15 pooled (finished trees), paired with plain run-12 trees, test window.",
    )


# %% B16: NEST per season
def b16_nest_season() -> None:
    s = pd.read_csv(NEST / "scores.csv")
    s = s[(s["room"] == 274) & (s["mode"] == "hist") & (s["h"].isin([96, 288]))]
    models = {
        "1-zone TiTe+nbr kstep_w": TUM,
        "nbr aug": MID,
        "1-zone Ti+nbr (2R1C) kstep_w": LIGHT,
        "1-zone Ti+nbr (2R1C) nll": GREY,
    }
    fig, axes = new(ncols=2, sharey=True)
    for ax, h in zip(axes, (96, 288), strict=True):
        for j, (m, c) in enumerate(models.items()):
            v = [
                s[(s["model"] == m) & (s["season"] == se) & (s["h"] == h)]["mae"].mean()
                for se in ("heating", "cooling", "pooled")
            ]
            ax.bar(np.arange(3) + (j - 1.5) * 0.2, v, width=0.19, color=c, label=m)
        ax.set_xticks(range(3), ["heating", "cooling", "pooled"])
        ax.set_title(f"horizon {h // 4} h")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("MAE / K")
    axes[0].legend(fontsize=8.5, loc="upper right")
    finish(
        fig,
        "b16_nest_season",
        "NEST bedroom 274 by season",
        "Data: NEST/UMAR, paper's split; 1276 heating + 617 cooling validation sequences.",
    )


# %% B20, B21: neural augmentation
def b20_nn_augment() -> None:
    t = keyed(md_table(NN16 / "tables.md", "Median RMSE / base RMSE"))
    n = keyed(md_table(NN16 / "tables.md", "Median RMSE [K] over buildings"))["n"]
    show = [
        ("four_cond", "four + cond (daily profiles)", MID),
        ("rw_osc_cond", "rw + osc + cond", MID),
        ("mlp", "MLP gain (in the model)", ORANGE),
        ("mlp_h", "MLP gain + conductance", ORANGE),
        ("base+ridge", "post-hoc ridge", GREY),
        ("base+gru", "post-hoc GRU", GREY),
        ("bestnn+gru", "best in-model + GRU", "black"),
    ]
    fig, axes = new(ncols=2, sharey=True)
    y = np.arange(len(show))[::-1]
    for ax, v in zip(axes, (1, 0), strict=True):
        for yi, (k, _lab, c) in zip(y, show, strict=True):
            r = t.loc[[(v, k)]].iloc[0]
            ax.plot([r["15min"], r["24h"]], [yi, yi], color=WGREY, lw=2, zorder=1)
            ax.scatter(r["15min"], yi, s=40, fc="white", ec=c, lw=1.8, zorder=3)
            ax.scatter(r["24h"], yi, s=45, color=c, zorder=3)
        ax.axvline(1, color="black", lw=0.8)
        ax.set_title(f"{VLAB[v]} (n = {int(n.loc[[(v, 'base')]].iloc[0])})")
        ax.set_xlabel("RMSE / RMSE of the plain model")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [s[1] for s in show])
    axes[1].scatter([], [], fc="white", ec="black", label="15 min")
    axes[1].scatter([], [], color="black", label="24 h")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside right upper", title="horizon")
    finish(
        fig,
        "b20_nn_augment",
        "Neural vs simple augmentation on fixed structures",
        "Data: 24 simulated buildings (aug24 set), run 16, run-12 structures, kstep_w; mean over "
        "test / late / next; median of paired ratios.",
    )


def b21_nn_length() -> None:
    r = pd.read_csv(NN16B / "results.csv")
    r = r.groupby(["building", "variant", "weeks", "vent"], as_index=False)["rmse_96"].mean()
    base = r[r["variant"] == "base"].set_index(["building", "weeks"])["rmse_96"]
    r = r[r["variant"] != "base"].copy()
    idx = pd.MultiIndex.from_frame(r[["building", "weeks"]])
    r["ratio"] = r["rmse_96"].to_numpy() / base.reindex(idx).to_numpy()
    fig, axes = new(ncols=2, sharey=True)
    nb = r["building"].nunique()
    for ax, v in zip(axes, [1, 0], strict=True):
        rv = r[r["vent"] == v]
        for var, c in [
            ("four_cond", MID),
            ("mlp", ORANGE),
            ("mlp_h", "#B85A1B"),
            ("mlp_time", GREEN),
            ("mlp_day", LIGHT),
            ("mlp_rhts", GREY),
        ]:
            g = rv[rv["variant"] == var].groupby("weeks")["ratio"].median()
            if len(g):
                print(f"b21 vent {v} {var}: " + ", ".join(f"{w}w {x:.2f}" for w, x in g.items()))
                ax.plot(g.index, g.values, marker="o", color=c, lw=2, label=var)
        ax.axhline(1, color="black", lw=0.8)
        ax.set_xticks([4, 8, 16])
        ax.set_xlabel("training length / weeks")
        ax.set_title(f"{VLAB[v]} ({rv['building'].nunique()} buildings)")
    axes[0].set_ylabel("24 h RMSE / plain model (same length)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    finish(
        fig,
        "b21_nn_length",
        "MLP element vs training length",
        f"Data: run 16b, {nb} aug24 buildings, run-12 structures; mean over test / late / next; "
        "median of paired ratios to the plain refit with the same training length.",
    )


# %% B22: constrained augmentation (run 17 A)
def b22_constrained() -> None:
    f = R17A / "analysis" / "results.csv"
    fig, axes = new(ncols=2, sharey=True)
    if not f.exists() or pd.read_csv(f).empty:
        for ax in axes:
            ax.axis("off")
        axes[0].text(
            0.0,
            0.5,
            "Run 17 (constrained augmentation): no finished fits yet.\n"
            "Refresh: analyse_17_constrained.py --fixed, then rerun this script.",
            fontsize=11,
            color=ORANGE,
        )
        n = 0
    else:
        R = pd.read_csv(f)
        base = R[R["variant"] == "base"].set_index("building")
        order = [v for v in R["variant"].unique() if v != "base"]
        n = R["building"].nunique()
        for ax, col, lab in zip(
            axes,
            ["rmse_24h", "UA_env"],
            ["24 h RMSE / plain refit", "envelope conductance / plain refit"],
            strict=True,
        ):
            for i, v in enumerate(order):
                s = R[R["variant"] == v]
                x = s[col].to_numpy() / base.reindex(s["building"])[col].to_numpy()
                c = TUM if ("frz" in v or "condp" in v or "l2" in v) else GREY
                ax.scatter(x, np.full(len(x), i), s=14, color=c, alpha=0.5)
                print(f"b22 {v} {col}: median {np.nanmedian(x):.3f}")
                ax.scatter(np.nanmedian(x), i, s=90, marker="|", color="black", lw=2.5)
            ax.axvline(1, color="black", lw=0.8)
            ax.set_xscale("log")
            ax.set_xlabel(lab)
            ax.set_yticks(range(len(order)), order)
    finish(
        fig,
        "b22_constrained",
        "Constrained augmentation on fixed structures",
        f"Data: run 17 A, {n} buildings (aug24 subset), run-12 structures; frz = physics "
        "frozen, condp = peak-only conductance, l2 = element penalty. Bar = median.",
    )


# %% main
FIGURES = [
    struct_1213_report,
    f01_net_icon,
    f03_kstep_horizon,
    f04_structure_discovery,
    f05_two_searches,
    f06_complexity_vs_error,
    f07_season_matrix,
    f09_augmentation,
    f10_nest,
    f11_discovered_structure,
    f12_final_protocol,
    f13_two_lengths,
    b01_single_vs_multi,
    b02_fixed_models,
    b03_lr_vs_val,
    b04_start_variants,
    b05_floor_rooms,
    b05_tree_length,
    b06_real_houses,
    b07_floors_box,
    b09_season_by_vent,
    b10_learning_curve,
    b13_elements_fixed,
    b14_insearch_cost,
    b16_nest_season,
    b20_nn_augment,
    b21_nn_length,
    b22_constrained,
]

if __name__ == "__main__":
    want = [a for a in sys.argv[1:] if not a.startswith("--")] or (REPORT_FIGS if REPORT else [])
    for f in FIGURES:
        if want and not any(f.__name__.startswith(w) for w in want):
            continue
        try:
            f()
        except Exception as e:  # keep going: one missing input must not block the rest
            print(f"FAILED {f.__name__}: {type(e).__name__}: {e}")
