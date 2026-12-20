"""Figure style and notation for docs/report (owner 2026-11-24, notes/25h_figure_style.md).

Notation, used in every report figure:
- Units in parentheses (IEEE): "RMSE (K)", "Forecast horizon (h)"; never "/" for units.
- Ratios: "Relative RMSE" = RMSE of a model / RMSE of a reference model on the same building,
  median over buildings; dimensionless, so no unit. The reference is named in the legend or on
  the line at 1, never in the axis label.
- Losses as in the text: nll, kstep, kstep_w = $\\mathrm{kstep}_w$ (upright name, italic w).
- Sentence case, short labels; panels "(a) ...", "(b) ..." when a figure has several.
Fonts: TeX Gyre Termes (the report font), 8 pt labels, 7.5 pt ticks, 7 pt legends; math in
Termes too. Figures are drawn at the report column (8.82 cm) or text width (18.07 cm) and placed
at 100 %, so these sizes are the printed sizes.
"""

from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report" / "figures"
CM = 1 / 2.54
COL, WIDE = 8.82 * CM, 18.07 * CM

# TUM palette (template theme1.xml); ventilation always blue / orange
TUM, DARK, LIGHT, MID = "#0065BD", "#005293", "#98C6EA", "#64A0C8"
ORANGE, GREEN, WGREY, GREY = "#E37222", "#A2AD00", "#DAD7CB", "#999999"
VENT = {1: TUM, 0: ORANGE}
VLAB = {1: "Mechanical", 0: "Natural"}

# labels
KSTEPW = r"$\mathrm{kstep}_w$"
KSTEP = r"$\mathrm{kstep}$"
NLL = r"$\mathrm{nll}$"
HORIZON = "Forecast horizon (h)"
REL = "Relative RMSE"
HOURS = {1: 0.25, 4: 1, 24: 6, 96: 24}

STYLE = {
    "font.family": "serif",
    "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "TeX Gyre Termes",
    "mathtext.it": "TeX Gyre Termes:italic",
    "mathtext.bf": "TeX Gyre Termes:bold",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "axes.titlelocation": "left",
    "axes.titleweight": "normal",
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "legend.title_fontsize": 7,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.6,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.2,
    "svg.fonttype": "path",
    "pdf.fonttype": 42,
}


def apply() -> None:
    """(Re)apply the report style, e.g. after importing a script that sets its own rcParams."""
    plt.rcParams.update(STYLE)


apply()


def horizon_axis(ax: plt.Axes, label: bool = True) -> None:
    """Log horizon axis with the four reported horizons."""
    ax.set_xscale("log")
    ax.set_xticks(list(HOURS.values()), ["0.25", "1", "6", "24"])
    ax.minorticks_off()
    if label:
        ax.set_xlabel(HORIZON)


def save(fig: plt.Figure, name: str) -> None:
    """Write docs/report/figures/<name>.{svg,pdf,png}."""
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", name)
