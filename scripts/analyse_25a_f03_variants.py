# %% [markdown]
# Report check 25a: variants of figure f03 (training loss vs forecast horizon, run 22k block A,
# 90 simulated buildings, fixed models, 4 training weeks, test window) for the owner to choose
# from (notes/25a_report_verify_criterion.md). Models are named by their RC network instead of
# S3 / M2. RMSE of S models = house-mean temperature, of M models = mean over the room RMSEs.
# Report style (IEEE column width, 8 pt serif). No fitting.
# Run: python scripts/analyse_25a_f03_variants.py
#   writes runs/20261122_report_figure_variants/f03/f03_v<i>_<name>.{png,svg}

# %%
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R22K = Path("runs/20261022_170633_22k_fixedmodels")
OUT = Path("runs/20261122_report_figure_variants/f03")
CM = 1 / 2.54
COL = 8.82 * CM  # IEEE column width (charged-ieee on A4)
TUM, ORANGE, GREY = "#0065BD", "#E37222", "#999999"
HOURS = {1: 0.25, 4: 1, 24: 6, 96: 24}
LOSSES = {  # training loss: line style
    "kstep_w": dict(color=TUM, lw=1.8, marker="o", zorder=3),
    "nll": dict(color="black", lw=1.1, marker="s"),
    "kstep": dict(color=GREY, lw=1.1, marker="^", ls="--"),
}
NAMES = {  # model: label by RC network
    "S1": "single-zone 1R1C",
    "S2": "single-zone 2R2C (series)",
    "S3": "single-zone 2R2C",
    "M1": "multi-zone, rooms uncoupled",
    "M2": "multi-zone, rooms coupled",
}
VENT = {0: "natural", 1: "mechanical"}
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["TeX Gyre Termes", "Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.titlelocation": "left",
        "svg.fonttype": "path",
    }
)


# %% data
def load() -> pd.DataFrame:
    """Long table: model, loss, building, vent, horizon h, rmse, ratio to the kstep_w fit."""
    d = pd.read_csv(R22K / "jobs.csv")
    d = d[(d["block"] == "A") & (d["kind"] == "fit") & (d["Use"] < 1000)].copy()
    d["building"] = d["path"].map(lambda p: Path(p).stem)
    rows = []
    for h, hh in HOURS.items():
        s = d[["model", "loss", "building", "vent", f"test_rmse_{h}"]].copy()
        s = s.rename(columns={f"test_rmse_{h}": "rmse"})
        s["h"] = hh
        rows.append(s)
    L = pd.concat(rows, ignore_index=True)
    ref = L[L["loss"] == "kstep_w"].set_index(["model", "building", "h"])["rmse"]
    L["ratio"] = (
        L["rmse"].to_numpy()
        / ref.reindex(pd.MultiIndex.from_frame(L[["model", "building", "h"]])).to_numpy()
    )
    return L


def q(s: pd.Series) -> pd.Series:
    return pd.Series({"lo": s.quantile(0.25), "med": s.median(), "hi": s.quantile(0.75)})


def stats(L: pd.DataFrame, col: str, by: list[str]) -> pd.DataFrame:
    return L.groupby([*by, "h"])[col].apply(q).unstack()


# %% helpers
def hx(ax: plt.Axes, log: bool = True) -> None:
    if log:
        ax.set_xscale("log")
    ax.set_xticks(list(HOURS.values()), ["0.25", "1", "6", "24"])
    ax.minorticks_off()
    ax.set_xlabel("forecast horizon / h")


def ratio_y(ax: plt.Axes) -> None:
    ax.set_yscale("log")
    ticks = [0.5, 0.7, 1, 1.4, 2, 3]
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.axhline(1, color=TUM, lw=0.8)


def band_lines(ax, S: pd.DataFrame, losses, band: bool = True) -> None:
    for loss in losses:
        s = S.loc[loss]
        kw = LOSSES[loss]
        ax.plot(s.index, s["med"], label=loss, ms=3.5, **kw)
        if band:
            ax.fill_between(s.index, s["lo"], s["hi"], color=kw["color"], alpha=0.15, lw=0)


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", OUT / name)


# %% variants
def v1_abs_band(L: pd.DataFrame) -> None:
    """Current figure + 25-75 % band, absolute RMSE, pooled over ventilation."""
    fig, axes = plt.subplots(1, 2, figsize=(COL, 5.6 * CM), layout="constrained")
    for ax, m in zip(axes, ["S3", "M2"], strict=True):
        band_lines(ax, stats(L[L["model"] == m], "rmse", ["loss"]), LOSSES)
        hx(ax)
        ax.set_title(NAMES[m])
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("test RMSE / K")
    axes[1].legend(title="training loss", loc="upper left")
    save(fig, "f03_v1_abs_band")


def v2_abs_vent(L: pd.DataFrame) -> None:
    """Absolute RMSE by ventilation (rows) and model (columns), median + 25-75 % band."""
    fig, axes = plt.subplots(2, 2, figsize=(COL, 8.5 * CM), layout="constrained", sharex=True)
    for i, v in enumerate((0, 1)):
        for j, m in enumerate(("S3", "M2")):
            ax = axes[i, j]
            s = L[(L["model"] == m) & (L["vent"] == v)]
            band_lines(ax, stats(s, "rmse", ["loss"]), LOSSES)
            hx(ax)
            ax.set_ylim(bottom=0)
            ax.set_title(f"{NAMES[m].split(', ')[0]}, {VENT[v]} vent.")
            if j == 0:
                ax.set_ylabel("test RMSE / K")
            if i == 0:
                ax.set_xlabel("")
    axes[1, 1].legend(title="training loss", loc="upper left")
    save(fig, "f03_v2_abs_by_vent")


def v3_ratio_band(L: pd.DataFrame) -> None:
    """Paired ratio to the kstep_w fit of the same building, median + 25-75 % band, pooled."""
    fig, axes = plt.subplots(1, 2, figsize=(COL, 5.6 * CM), layout="constrained", sharey=True)
    for ax, m in zip(axes, ["S3", "M2"], strict=True):
        band_lines(ax, stats(L[L["model"] == m], "ratio", ["loss"]), ["nll", "kstep"])
        hx(ax)
        ratio_y(ax)
        ax.set_title(NAMES[m])
    axes[0].set_ylabel("RMSE / RMSE of the kstep_w fit")
    axes[1].legend(title="training loss", loc="upper right")
    save(fig, "f03_v3_ratio_band")


def v4_ratio_box(L: pd.DataFrame) -> None:
    """Paired ratio to kstep_w as boxes (25-75 %, whiskers 5-95 %) per horizon, pooled."""
    fig, axes = plt.subplots(1, 2, figsize=(COL, 5.6 * CM), layout="constrained", sharey=True)
    hs = list(HOURS.values())
    for ax, m in zip(axes, ["S3", "M2"], strict=True):
        for k, loss in enumerate(("nll", "kstep")):
            s = L[(L["model"] == m) & (L["loss"] == loss)]
            data = [s.loc[s["h"] == h, "ratio"].dropna() for h in hs]
            pos = np.arange(len(hs)) + (k - 0.5) * 0.36
            c = LOSSES[loss]["color"]
            ax.boxplot(data, positions=pos, widths=0.3, whis=(5, 95), showfliers=False,
                       patch_artist=True, boxprops=dict(facecolor=c, alpha=0.35, color=c),
                       medianprops=dict(color=c, lw=1.5), whiskerprops=dict(color=c),
                       capprops=dict(color=c))  # fmt: skip
            ax.plot([], [], color=c, lw=4, alpha=0.5, label=loss)
        ax.set_xticks(range(len(hs)), ["0.25", "1", "6", "24"])
        ax.set_xlabel("forecast horizon / h")
        ratio_y(ax)
        ax.set_title(NAMES[m])
    axes[0].set_ylabel("RMSE / RMSE of the kstep_w fit")
    axes[1].legend(title="training loss", loc="upper right")
    save(fig, "f03_v4_ratio_box")


def v5_ratio_vent(L: pd.DataFrame) -> None:
    """Paired ratio to kstep_w, median by ventilation (solid mechanical, dotted natural)."""
    fig, axes = plt.subplots(1, 2, figsize=(COL, 5.6 * CM), layout="constrained", sharey=True)
    for ax, m in zip(axes, ["S3", "M2"], strict=True):
        S = stats(L[L["model"] == m], "ratio", ["loss", "vent"])
        for loss in ("nll", "kstep"):
            c = LOSSES[loss]["color"]
            for v, ls in ((1, "-"), (0, ":")):
                s = S.loc[(loss, v)]
                ax.plot(s.index, s["med"], color=c, ls=ls, marker=LOSSES[loss]["marker"], ms=3)
        hx(ax)
        ratio_y(ax)
        ax.set_title(NAMES[m])
    for loss in ("nll", "kstep"):
        axes[1].plot([], [], color=LOSSES[loss]["color"], label=loss)
    axes[1].plot([], [], color="black", ls="-", label="mechanical")
    axes[1].plot([], [], color="black", ls=":", label="natural")
    axes[0].set_ylabel("RMSE / RMSE of the kstep_w fit")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    fig.set_size_inches(COL, 6.4 * CM)
    save(fig, "f03_v5_ratio_by_vent")


def v6_ratio_all_models(L: pd.DataFrame) -> None:
    """nll / kstep_w and kstep / kstep_w for all five fixed models (medians), pooled."""
    fig, axes = plt.subplots(1, 2, figsize=(COL, 5.6 * CM), layout="constrained", sharey=True)
    cols = {"S1": "#98C6EA", "S2": "#64A0C8", "S3": TUM, "M1": "#F2B48A", "M2": ORANGE}
    for ax, loss in zip(axes, ("nll", "kstep"), strict=True):
        S = stats(L[L["loss"] == loss], "ratio", ["model"])
        for m, c in cols.items():
            s = S.loc[m]
            ax.plot(s.index, s["med"], color=c, marker="o", ms=3, lw=1.2, label=NAMES[m])
        hx(ax)
        ratio_y(ax)
        ax.set_title(f"{loss} / kstep_w")
    axes[0].set_ylabel("median RMSE ratio")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    fig.set_size_inches(COL, 7.0 * CM)
    save(fig, "f03_v6_ratio_all_models")


# %% main
if __name__ == "__main__":
    L = load()
    for f in (v1_abs_band, v2_abs_vent, v3_ratio_band, v4_ratio_box, v5_ratio_vent,
              v6_ratio_all_models):  # fmt: skip
        f(L)
    print("n buildings", L["building"].nunique(), L.groupby("vent")["building"].nunique().to_dict())
