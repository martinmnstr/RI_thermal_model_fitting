# %% [markdown]
# Report figures in the common style and notation of scripts/report_style.py (owner's picks of
# 2026-11-24, notes/25h_figure_style.md). Data loaders come from the variant scripts and
# figures_presentation.py; only the drawing lives here.
#   f03 loss vs horizon        (f03 v3: relative RMSE to the kstep_w fit, 25-75 % band)
#   f04 structure discovery    (f04 v3 + tree counts, steps 1-17, 15 min and 24 h paths)
#   f06 complexity vs error    (f06 v2: room count as marker shape)
#   f07 season matrix, 4 weeks and one year (run 12 yearfit)
#   f07b season matrix, 4 and 12 weeks and their ratio (216 buildings, notes/25g sec. 4)
#   f10 NEST/UMAR, f12 final protocol (layout unchanged, labels only)
#   f15 error shares (test window, notes/25g sec. 3)
#   f13 two training lengths, one building (network drawing of figures_presentation)
# Run: uv run --no-sync python scripts/figures_report.py [f03 f04 ...]  -> docs/report/figures/

# %%
import sys
from pathlib import Path

sys.argv.append("--report")  # report mode of figures_presentation (paths, loaders)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figures_presentation as fp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import report_style as rs  # noqa: E402  (after fp, whose rcParams it overrides)
from matplotlib.colors import LogNorm, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

CM, COL, WIDE = rs.CM, rs.COL, rs.WIDE
RUNS = rs.ROOT / "runs"
SEASONS = ["winter", "spring", "summer", "autumn"]


# %% f03: training loss vs horizon, relative to the kstep_w fit of the same building
def f03() -> None:
    import analyse_25a_f03_variants as v

    rs.apply()
    L = v.load()
    style = {"nll": dict(color="black", marker="s", label=rs.NLL),
             "kstep": dict(color=rs.GREY, marker="^", ls="--", label=rs.KSTEP)}  # fmt: skip
    names = {"S3": "(a) Single-zone 2R2C", "M2": "(b) Multi-zone, rooms coupled"}
    fig, axes = plt.subplots(1, 2, figsize=(COL, 5.4 * CM), layout="constrained", sharey=True)
    for ax, (m, title) in zip(axes, names.items(), strict=True):
        S = v.stats(L[L["model"] == m], "ratio", ["loss"])
        for loss, kw in style.items():
            s = S.loc[loss]
            ax.plot(s.index, s["med"], ms=3, **kw)
            ax.fill_between(s.index, s["lo"], s["hi"], color=kw["color"], alpha=0.15, lw=0)
        ax.axhline(1, color=rs.TUM, lw=1.2, label=f"{rs.KSTEPW} (reference)")
        rs.horizon_axis(ax)
        ax.set_yscale("log")
        ax.set_yticks([0.5, 0.7, 1, 1.4, 2, 3], ["0.5", "0.7", "1", "1.4", "2", "3"])
        ax.minorticks_off()
        ax.set_title(title)
    axes[0].set_ylabel(rs.REL)
    axes[1].legend(title="Training loss", loc="upper right")
    rs.save(fig, "f03_kstep_horizon")


# %% f04: accepted move per step (counts) and the error along the path
def f04() -> None:
    A = RUNS / "20261122_192227_25b_verify_search"
    S = pd.read_csv(A / "steps.csv")
    Er = fp.struct_1213()[2]
    cat = ["floor", "wall / mass node", "direct edge", "solar on mass", "stop"]
    clab = ["Floor node", "Wall / mass node", "Direct edge", "Solar on mass", "Search stopped"]
    ccol = [rs.ORANGE, rs.MID, rs.LIGHT, rs.GREEN, rs.WGREY]
    fig, axes = plt.subplots(2, 1, figsize=(COL, 10.5 * CM), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": [1.25, 1]})  # fmt: skip
    ax = axes[0]
    n = S.groupby("k").size()
    bottom = np.zeros(len(n))
    for c, lab, col in zip(cat, clab, ccol, strict=True):
        h = S[S.accepted == c].groupby("k").size().reindex(n.index, fill_value=0).to_numpy()
        ax.bar(n.index, h, bottom=bottom, color=col, label=lab, width=0.8)
        bottom += h
    for k, m in n.items():
        if k % 2 == 1:
            ax.text(k, m + 10, f"{m}", ha="center", va="bottom", fontsize=6, color="#555555")
    ax.set_ylim(0, n.max() * 1.12)
    ax.set_ylabel("Trees at step $k$")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", title="Accepted move")
    ax.set_title("(a) Accepted move")
    # error path: median after k accepted moves (no band, owner 2026-11-29)
    bx = axes[1]
    lc = {1: "black", 0: "#9C0D16"}  # not the move colours above
    for v in (1, 0):
        e = Er[Er.vent == v]
        for col, ls in (("rel", "-"), ("rel1", "--")):
            med = e.groupby("k")[col].median()
            bx.plot(med.index, med, color=lc[v], ls=ls, lw=1.2, marker="o", ms=1.8)
    bx.axhline(1, color="black", lw=0.6)
    bx.set_ylabel("RMSE relative to start")
    bx.set_xlabel("Forward step $k$")
    bx.set_title("(b) Test error along the search path")
    h = [
        Line2D([], [], color=lc[1], label="Mechanical"),
        Line2D([], [], color=lc[0], label="Natural"),
        Line2D([], [], color="grey", label="24 h"),
        Line2D([], [], color="grey", ls="--", label="15 min"),
    ]
    bx.legend(handles=h, loc="lower left", ncols=2)
    bx.set_xticks(range(1, int(n.index.max()) + 1, 2))
    bx.set_xlim(-0.6, n.index.max() + 0.6)
    rs.save(fig, "f04_structure_discovery")


# %% f06: model size vs 24 h error, room count as marker
def f06() -> None:
    T = pd.read_csv(RUNS / "20261122_192227_25b_verify_search" / "trees.csv")
    sp = lambda a, b: a.rank().corr(b.rank())  # noqa: E731
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDE, 6.3 * CM), sharey=True, layout="constrained",
                                 gridspec_kw={"width_ratios": [5, 1.1]})  # fmt: skip
    mk = {5: "o", 6: "s", 7: "^"}
    for v in (1, 0):
        s = T[T.vent == v]
        lab = f"{rs.VLAB[v]} ($n$ = {len(s)}, $\\rho$ = {sp(s.n_params, s.test_24h):+.2f})"
        for r, m in mk.items():
            q = s[s.rooms == r]
            ax.scatter(q.n_params, q.test_24h, s=11, marker=m, color=rs.VENT[v], alpha=0.8,
                       ec="white", lw=0.2, label=lab if r == 5 else None)  # fmt: skip
    ax.add_artist(ax.legend(loc="upper left"))
    rooms = [Line2D([], [], ls="", marker=m, ms=4, color=rs.GREY, label=f"{r} rooms")
             for r, m in mk.items()]  # fmt: skip
    ax.legend(handles=rooms, loc="upper left", bbox_to_anchor=(0.42, 1))
    ax.set_xlabel("Number of parameters")
    ax.set_ylabel("24 h RMSE (K)")
    ax.set_ylim(0, 2.6)
    b = bx.boxplot([T.loc[T.vent == v, "test_24h"] for v in (1, 0)], widths=0.6,
                   patch_artist=True, showfliers=False)  # fmt: skip
    for p, v in zip(b["boxes"], (1, 0), strict=True):
        p.set(facecolor=rs.VENT[v], alpha=0.85)
    for m in b["medians"]:
        m.set(color="black")
    bx.set_xticks([1, 2], ["Mech.", "Nat."])
    bx.grid(axis="x", visible=False)
    rs.save(fig, "f06_complexity_vs_error")


# %% f07 / f07b: season matrices
def heat(
    ax, m: pd.DataFrame, rows: list[str], norm, cmap, dark, xlabel: str = "Test season"
) -> plt.cm.ScalarMappable:
    """Annotated heatmap; boxes on the diagonal (exact cell edges, drawn on top of separator
    lines); rows that are all NaN stay empty (keeps panels with and without a year row aligned)."""
    im = ax.imshow(m.to_numpy(), cmap=cmap, norm=norm, aspect="auto")
    empty = m.isna().all(axis=1).to_numpy()
    for (i, j), val in np.ndenumerate(m.to_numpy()):
        if empty[i]:
            continue
        ax.text(j, i, "–" if np.isnan(val) else f"{val:.2f}", ha="center", va="center",
                fontsize=7, color="white" if dark(val) else "black")  # fmt: skip
    for k in range(4):
        ax.add_patch(plt.Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, ec="black", lw=1.2,
                                   zorder=5, clip_on=False))  # fmt: skip
    cols = [c[:1].upper() + c[1:] for c in map(str, m.columns)]
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right",
                  rotation_mode="anchor")  # fmt: skip
    ax.set_yticks(range(len(rows)), [r if not e else "" for r, e in zip(rows, empty, strict=True)])
    ax.set_xlabel(xlabel)
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def gaps(ax, rows: bool = True, cols: bool = False) -> None:
    """White gaps before the year row (row 4) and the last column (col 4). Drawn as narrow
    spans inside those cells, so the diagonal boxes end on the matrix edge."""
    if rows:
        ax.axhspan(3.5, 3.62, color="white", lw=0, zorder=3)
    if cols:
        ax.axvspan(3.5, 3.62, color="white", lw=0, zorder=3)


def rmse_cbar(fig, im, ax) -> None:
    cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
    cb.set_label("24 h RMSE (K)")
    cb.set_ticks([0.4, 0.6, 1, 2, 3], labels=["0.4", "0.6", "1", "2", "3"])
    cb.minorticks_off()


def f07() -> None:
    s = pd.read_csv(fp.R12 / "analysis" / "yearfit" / "scores.csv")
    rows = [*SEASONS, "year"]
    m = s.groupby(["fit", "test"])["rmse_96"].median().unstack().loc[rows, SEASONS]
    fig, ax = plt.subplots(figsize=(COL, 6.4 * CM), layout="constrained")
    labels = [f"4 weeks, {x}" for x in SEASONS[:3]] + ["4 weeks, autumn\n(search window)",
                                                       "One year"]  # fmt: skip
    im = heat(ax, m, labels, LogNorm(0.35, 3.0), fp.BLUES, lambda v: v > 0.95)
    ax.axhline(3.5, color="white", lw=4)
    ax.set_ylabel("Training data")
    rmse_cbar(fig, im, ax)
    rs.save(fig, "f07_season_matrix")


def f07b() -> None:
    S = pd.read_csv(sorted(RUNS.glob("*_25g_season12_full"))[-1] / "scores.csv")
    mats = [S[S["length"] == ln].pivot_table("24h", "train", "test", "median").loc[SEASONS, SEASONS]
            for ln in ("4w", "12w")]  # fmt: skip
    p = S.pivot_table("24h", ["building", "train", "test"], "length")
    r = (p["12w"] / p["4w"]).groupby(["train", "test"]).median().unstack().loc[SEASONS, SEASONS]
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 5.6 * CM), layout="constrained")
    rows = [s.capitalize() for s in SEASONS]
    for ax, m, t in zip(axes[:2], mats, ("(a) 4w", "(b) 12w"),
                        strict=True):  # fmt: skip
        im = heat(ax, m, rows, LogNorm(0.35, 3.0), fp.BLUES, lambda v: v > 0.95)
        ax.set_title(t)
    rmse_cbar(fig, im, axes[:2])
    im = heat(axes[2], r, rows, TwoSlopeNorm(1, 0.4, 1.6), "RdBu_r", lambda v: v < 0.55)
    axes[2].set_title("(c) 12 vs 4 weeks, paired")
    cb = fig.colorbar(im, ax=axes[2], shrink=0.9, pad=0.02)
    cb.set_label(rs.REL)
    axes[0].set_ylabel("Training season")
    rs.save(fig, "f07b_season_matrix_12w")


def f07c() -> None:
    """One season matrix (notes/25k): (a) 4w structure refitted on 4 weeks per season and on one
    year (last row), with the runs' own test window as anchor column; (b) more data for the
    fit: 4w structure refitted on 12 vs 4 weeks; (c) more data for the search: 12w vs 4w
    structure, both refitted on 12 weeks.
    (b) x (c) per building = 12w on 12 weeks vs 4w on 4 weeks. Ratios: median of per-building."""
    S = pd.read_csv(sorted(RUNS.glob("*_25k_season_struct"))[-1] / "scores.csv")
    cols = [*SEASONS, "run"]
    S = S.assign(k=S["struct"] + "/" + S["length"])
    m = S[S["k"] == "4w/4w"].pivot_table("24h", "train", "test", "median")
    p = S.pivot_table("24h", ["building", "train", "test"], "k")

    def ratio(a: str, b: str) -> pd.DataFrame:
        return (p[a] / p[b]).groupby(["train", "test"]).median().unstack()

    year = S[S["k"] == "4w/year"].groupby("test")["24h"].median().rename("year")
    mats = [pd.concat([m.T, year], axis=1).T, ratio("4w/12w", "4w/4w"), ratio("12w/12w", "4w/12w")]
    for k, x in enumerate(mats):
        mats[k] = x.reindex(index=[*SEASONS, "year"], columns=cols)  # empty year row in (b), (c)
        mats[k].loc[mats[k].index != "autumn", "run"] = np.nan  # anchor: the runs' setting only
        mats[k].columns = [*SEASONS, "Test window\n(runs)"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 5.8 * CM), layout="constrained")
    rows = [*(s.capitalize() for s in SEASONS), "One year"]
    im = heat(axes[0], mats[0], rows, LogNorm(0.35, 3.0), fp.BLUES, lambda v: v > 0.95)
    rmse_cbar(fig, im, axes[0])
    titles = ("(a) 4w, refitted per season", "(b) Fit: 12 vs 4 weeks", "(c) Search: 12w vs 4w")
    for ax, x in zip(axes[1:], mats[1:], strict=True):
        im = heat(ax, x, rows, TwoSlopeNorm(1, 0.4, 1.6), "RdBu_r", lambda v: v < 0.55)
        ax.set_yticklabels([])
    cb = fig.colorbar(im, ax=axes[1:], shrink=0.9, pad=0.02)
    cb.set_label(rs.REL)
    for ax, t in zip(axes, titles, strict=True):
        ax.set_title(t)
        gaps(ax, rows=True, cols=True)
    axes[0].set_ylabel("Training season")
    rs.save(fig, "f07c_season_matrix")


def f07d(vent: int | None = None, name: str = "f07d_season_matrix_abs") -> None:
    """Absolute variant of f07c (owner 2026-12-02): levels on one colour scale, (a) 4w
    structure on 4 weeks (+ one year), (b) 4w structure on 12 weeks, (c) 12w structure on 12
    weeks (+ one year); a -> b: longer fit, b -> c: longer search. Season names (dates in
    @tab-split); the autumn row ends on the runs' training end and its autumn test is the
    runs' next window, so no anchor column."""
    S = pd.read_csv(sorted(RUNS.glob("*_25k_season_struct"))[-1] / "scores.csv")
    S = S[S["test"] != "run"].assign(k=lambda x: x["struct"] + "/" + x["length"])
    if vent is not None:  # one ventilation type only (f07e / f07f, owner 2026-12-03)
        S = S[S["vent"] == vent]
    mats = []
    for k in ("4w/4w", "4w/12w", "12w/12w"):
        x = S[S["k"] == k].pivot_table("24h", "train", "test", "median")
        yk = k.split("/")[0] + "/year"  # one-year refit of the same structure, in (a) and (c)
        if k != "4w/12w" and (S["k"] == yk).any():
            year = S[S["k"] == yk].groupby("test")["24h"].median().rename("year")
            x = pd.concat([x.T, year], axis=1).T
        x = x.reindex(index=[*SEASONS, "year"], columns=SEASONS)
        x.columns = [c.capitalize() for c in SEASONS]
        mats.append(x)
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 5.4 * CM), layout="constrained")
    rows = ["Winter", "Spring", "Summer", "Autumn (runs)", "One year"]
    titles = ("(a) 4w on 4 weeks", "(b) 4w on 12 weeks", "(c) 12w on 12 weeks")
    for ax, x, t in zip(axes, mats, titles, strict=True):
        im = heat(ax, x, rows, LogNorm(0.35, 3.0), fp.BLUES, lambda v: v > 0.95,
                  xlabel="Test season, one year later")  # fmt: skip
        ax.set_title(t)
        gaps(ax)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    rmse_cbar(fig, im, axes)
    axes[0].set_ylabel("Training season")
    rs.save(fig, name)


def f07e() -> None:
    """f07d, mechanically ventilated buildings only (108)."""
    f07d(1, "f07e_season_matrix_mech")


def f07f() -> None:
    """f07d, naturally ventilated buildings only (108), for comparison with f07e."""
    f07d(0, "f07f_season_matrix_nat")


# %% f16: residual spectrum (backup)
def f16() -> None:
    """Median periodogram of the forecast errors of the plain refits (24 aug24 buildings, test
    window; runs/*_28_residuals), 15 min (innovations) and 24 h, by ventilation type."""
    S = pd.read_csv(sorted(RUNS.glob("*_28_residuals"))[-1] / "spectrum.csv")
    S = S[S["cpd"] > 0].assign(period=lambda x: 24 / x["cpd"])
    fig, axes = plt.subplots(1, 2, figsize=(COL, 5.4 * CM), sharey=True, layout="constrained")
    for ax, h in zip(axes, ("15 min", "24 h"), strict=True):
        for v, col, lab in ((1, rs.TUM, "Mechanical"), (0, rs.ORANGE, "Natural")):
            x = S[(S["h"] == h) & (S["vent"] == v)].sort_values("period")
            ax.plot(x["period"], x["p"], color=col, lw=0.9, label=lab)
        for P in (24, 12):
            ax.axvline(P, color=rs.LIGHT, lw=0.6, ls="--", zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1, 24 * 14)
        ax.set_xticks([1, 3, 6, 12, 24, 72, 168], ["1", "3", "6", "12", "24", "72", "168"])
        ax.minorticks_off()
        ax.set_xlabel("Period (h)")
        ax.set_title(f"{h} error")
    axes[0].set_ylabel("Share of error variance")
    axes[0].legend(frameon=False, fontsize=7)
    rs.save(fig, "f16_residual_spectrum")


def f16b() -> None:
    """Whiteness check of the forecast errors as in Bacher2011 / Leprince2022: autocorrelation
    and cumulated periodogram, rows 15 min (innovations) and 24 h, median and interquartile
    range over rooms; plain refits, 24 aug24 buildings, test window. 95 % white-noise bounds in
    grey; for 24 h the autocorrelation below a lag of 24 h is there by construction (the
    forecasts overlap), so the band starts at 24 h and the periodogram gets the line only."""
    run = sorted(RUNS.glob("*_28_residuals"))[-1]
    A, C = pd.read_csv(run / "acf.csv"), pd.read_csv(run / "cp.csv")
    n = pd.read_csv(run / "rooms.csv").query("h == '15 min'")["n"].median()
    fig, axes = plt.subplots(2, 2, figsize=(COL, 9.5 * CM), layout="constrained", sharex="col")
    for r, h in enumerate(("15 min", "24 h")):
        ax_a, ax_c = axes[r]
        for v, col, lab in ((1, rs.TUM, "Mechanical"), (0, rs.ORANGE, "Natural")):
            a = A[(A["h"] == h) & (A["vent"] == v) & (A["lag_h"] > 0)]
            ax_a.fill_between(a["lag_h"], a["0.25"], a["0.75"], color=col, alpha=0.2, lw=0)
            ax_a.plot(a["lag_h"], a["0.5"], color=col, lw=0.9, label=lab)
            c = C[(C["h"] == h) & (C["vent"] == v)].assign(cph=lambda x: x["cpd"] / 24)
            ax_c.fill_between(c["cph"], c["0.25"], c["0.75"], color=col, alpha=0.2, lw=0)
            ax_c.plot(c["cph"], c["0.5"], color=col, lw=0.9)
        b, k, f = 1.96 / np.sqrt(n), 1.36 / np.sqrt(n / 2), np.array([0, 2])
        lo = 0 if h == "15 min" else 24
        ax_a.fill_between([lo, 72], -b, b, color="0.85", lw=0, zorder=0)
        if h == "15 min":
            ax_c.fill_between(f, f / 2 - k, f / 2 + k, color="0.85", lw=0, zorder=0)
        else:
            ax_c.plot(f, f / 2, color="0.6", lw=0.6, ls="--", zorder=0)
        ax_a.set_xlim(0, 72)
        ax_a.set_xticks([0, 24, 48, 72])
        ax_a.set_ylim(-0.2, 1)
        ax_c.set_xlim(0, 2)
        ax_c.set_ylim(0, 1)
        ax_a.set_ylabel(f"Autocorrelation, {h}")
        ax_c.set_ylabel(f"Cum. periodogram, {h}")
    axes[1, 0].set_xlabel("Lag (h)")
    axes[1, 1].set_xlabel("Frequency (1/h)")
    axes[0, 0].legend(frameon=False, fontsize=7)
    rs.save(fig, "f16b_residual_whiteness")


# %% f10: NEST/UMAR
def f10() -> None:
    s = pd.read_csv(fp.NEST / "scores.csv")
    s = s[(s["room"] == 274) & (s["mode"] == "hist") & (s["season"] == "pooled") & (s["h"] <= 288)]
    ours = {
        f"Ours: single zone, {rs.KSTEPW} (9 parameters)": ("1-zone TiTe+nbr kstep_w", rs.TUM),
        "Ours: two bedrooms, search with elements (30 parameters)": ("nbr aug", rs.GREEN),
    }
    paper = {"Di Natale et al.: RC 2R1C, one-step fit": ("paper RC 2R1C (one-step fit)"),
             "Di Natale et al.: PCNN, best seed": "paper PCNN, best seed",
             "Di Natale et al.: PCNN, mean of 6 seeds": "paper PCNN, 6-seed mean"}  # fmt: skip
    fig, ax = plt.subplots(figsize=(COL, 7.8 * CM), layout="constrained")
    for lab, (m, c) in ours.items():
        x = s[s["model"] == m].sort_values("h")
        ax.plot(x["h"] / 4, x["mae"], color=c, lw=2, label=lab, zorder=3)
    for lab, key in paper.items():
        v, c, ls, mk = fp.PAPER[key]
        ax.plot(fp.PAPER_H, v, color=c, ls=ls, marker=mk, ms=3.5, lw=1.1, label=lab)
    ax.set_xlabel(rs.HORIZON)
    ax.set_ylabel("MAE (K)")
    ax.set_xticks([1, 6, 12, 24, 48, 72])
    ax.set_xlim(0, 74)
    ax.set_ylim(0, 1.75)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center")
    rs.save(fig, "f10_nest")


# %% f12: 12w and 12w+ relative to 4w (layout of the current figure)
def f12() -> None:
    R = fp.run23_ratios()
    rng = np.random.default_rng(0)
    hz = {"15min": 0.25, "1h": 1, "6h": 6, "24h": 24}
    style = {"12w / 4w": dict(color=rs.MID, ls="--", marker="s", label="12w"),
             "12w+aug / 4w": dict(color=rs.TUM, ls="-", marker="o", lw=1.6,
                                  label="12w+")}  # fmt: skip
    wins = {"test": "Test (same season)", "late": "Late (+4 weeks)", "next": "Next (+1 year)"}
    fig, axes = plt.subplots(2, 3, figsize=(WIDE, 8.6 * CM), sharex=True, sharey=True,
                             layout="constrained")  # fmt: skip
    for i, v in enumerate((1, 0)):
        for j, (w, wl) in enumerate(wins.items()):
            ax = axes[i, j]
            for pair, kw in style.items():
                s = R[(R["pair"] == pair) & (R["window"] == w) & (R["vent"] == v)]
                st = [fp.median_ci(s.loc[s["metric"] == m, "r"].to_numpy(), rng) for m in hz]
                x = np.array(list(hz.values())) * (0.93 if "aug" not in pair else 1.07)
                med, lo, hi = (np.array(c) for c in zip(*st, strict=True))
                ax.errorbar(x, med, yerr=[med - lo, hi - med], ms=3.5, capsize=2, **kw)
            ax.axhline(1, color="black", lw=0.8, label="4w (reference)")
            rs.horizon_axis(ax, label=i == 1)
            if i == 0:
                ax.set_title(f"({'abc'[j]}) {wl}")
            if j == 0:
                ax.set_ylabel(f"{rs.VLAB[v]}\n{rs.REL}")
    axes[0, 2].legend(loc="lower right")
    rs.save(fig, "f12_final_protocol")


# %% f15: error shares by horizon (test window)
def f15() -> None:
    S = pd.read_csv(sorted(RUNS.glob("*_25g_error_shares_test"))[-1] / "shares.csv")
    hl = {1: "0.25", 4: "1", 24: "6", 96: "24"}
    parts = {"Window airing": ("wflow", rs.ORANGE), "Internal gains": ("ihs", rs.LIGHT),
             "Weather (solar, $T_a$, wind)": ("weather_x", rs.TUM)}  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(COL, 5.4 * CM), sharey=True, layout="constrained")
    for ax, v, t in zip(axes, (1, 0), ("(a) Mechanical", "(b) Natural"), strict=True):
        med = S[S["vent"] == v].groupby("h")[[c for c, _ in parts.values()]].median().clip(lower=0)
        x = np.arange(len(med))
        for k, (lab, (col, c)) in enumerate(parts.items()):
            ax.bar(x + (k - 1) * 0.27, med[col], width=0.27, color=c, label=lab)
        ax.set_xticks(x, [hl[h] for h in med.index])
        ax.set_xlabel(rs.HORIZON)
        ax.set_title(t)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Explained error variance $R^2$")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    rs.save(fig, "f15_error_shares")


# %% f15b: f15 with the weather bar split into its signals (variant, owner 2026-11-30)
def f15b() -> None:
    S = pd.read_csv(sorted(RUNS.glob("*_25g_error_shares_test"))[-1] / "shares.csv")
    hl = {1: "0.25", 4: "1", 24: "6", 96: "24"}
    weather = [("Outdoor temp. $T_a$", "Ta", rs.DARK), ("Solar", "Ps", rs.TUM),
               ("Wind", "wind", rs.LIGHT)]  # fmt: skip
    w = 0.27
    fig, axes = plt.subplots(1, 2, figsize=(COL, 5.8 * CM), sharey=True, layout="constrained")
    for ax, v, t in zip(axes, (1, 0), ("(a) Mechanical", "(b) Natural"), strict=True):
        cols = ["wflow", "ihs", "weather_x", *(c for _, c, _ in weather)]
        med = S[S["vent"] == v].groupby("h")[cols].median().clip(lower=0)
        x = np.arange(len(med))
        ax.bar(x - w, med["wflow"], width=w, color=rs.ORANGE, label="Window airing")
        ax.bar(x, med["ihs"], width=w, color="#F2B98F", label="Internal gains")
        # weather: height = the group fitted jointly; split in proportion to the single signals
        single = med[[c for _, c, _ in weather]]
        part = single.div(single.sum(axis=1), axis=0).mul(med["weather_x"], axis=0)
        bottom = np.zeros(len(med))
        for lab, c, col in weather:
            ax.bar(x + w, part[c], width=w, bottom=bottom, color=col, label=lab)
            bottom += part[c].to_numpy()
        ax.set_xticks(x, [hl[h] for h in med.index])
        ax.set_xlabel(rs.HORIZON)
        ax.set_title(t)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Explained error variance $R^2$")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    rs.save(fig, "f15b_error_signals")


# %% f13: one building, 4- and 12-week plain trees (network drawings of figures_presentation)
def f13() -> None:
    b, d4, d12, jb = fp.f13_pick()
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 6.6 * CM), layout="constrained")
    for ax, d, t in zip(axes, (d4, d12), ("(a) 4w", "(b) 12w"),
                        strict=True):  # fmt: skip
        fp.draw_network(ax, d)
        for txt in ax.texts:  # room names at the report label size
            txt.set_fontsize(7)
        ax.set_title(
            f"{t}\n24 h RMSE {d['test']['rmse_96']:.2f} K (test), "
            f"{d['test_late']['rmse_96']:.2f} K (late); {d['n_params']} parameters",
            loc="center",
        )
    h = [
        Line2D([], [], marker="o", ls="", mfc="white", mec=rs.TUM, mew=1.5, ms=7, label="Room air"),
        Line2D([], [], marker="s", ls="", color=rs.ORANGE, ms=6, label="Floor node (heating)"),
        Line2D([], [], marker="s", ls="", color=rs.MID, ms=6, label="Wall / mass node"),
        Line2D([], [], color=rs.TUM, lw=1.5, label="Room-room coupling"),
        Line2D([], [], color=rs.GREY, ls=(0, (2, 1.5)), lw=1.3, label="To ambient"),
    ]
    fig.legend(handles=h, loc="outside lower center", ncols=5)
    print("f13 building", b.split("_")[1], f"Jaccard {jb:.2f}")
    rs.save(fig, "f13_two_lengths")


# %%
if __name__ == "__main__":
    ALL = {
        f.__name__: f
        for f in (
            f03,
            f04,
            f06,
            f07,
            f07b,
            f07c,
            f07d,
            f07e,
            f07f,
            f10,
            f12,
            f13,
            f15,
            f15b,
            f16,
            f16b,
        )
    }
    for name in [a for a in sys.argv[1:] if a in ALL] or list(ALL):
        ALL[name]()
