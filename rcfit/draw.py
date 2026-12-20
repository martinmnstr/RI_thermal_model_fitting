"""Circuit diagrams of RC networks (matplotlib only).

Layout: zones (observed room air, blue) in one row, hidden nodes (thermal masses, grey)
below, ambient (outdoor air Ta) as a bar on top. Every node has its capacitance C to
ground; edges are resistances R (box on the line). Heating enters as an orange arrow,
solar gains as a yellow arrow. With `params`, R and C values are printed.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from rcfit.models import AMB, Network

ZONE, HIDDEN, HEAT, SOLAR, INK, MUTED = (
    "#2a78d6",
    "#8c8b86",
    "#eb6834",
    "#eda100",
    "#0b0b0b",
    "#52514e",
)
DX, Y_HIDDEN, R_NODE = 2.4, -2.4, 0.28


def _positions(net: Network) -> dict[int, np.ndarray]:
    """Zones in a row; each hidden node below the mean x of its neighbours."""
    pos = {k: np.array([k * DX, 0.0]) for k in range(net.n_zones)}
    used: list[float] = []
    for h in range(net.n_zones, net.n_nodes):
        nbrs = [b if a == h else a for a, b in net.edges if h in (a, b) and AMB not in (a, b)]
        known = [pos[k][0] for k in nbrs if k in pos]
        x = float(np.mean(known)) if known else (net.n_zones - 1) * DX / 2
        while any(abs(x - u) < 1.2 for u in used):  # avoid stacking hidden nodes
            x += 1.3
        used.append(x)
        pos[h] = np.array([x, Y_HIDDEN])
    return pos


def _resistor(ax: Axes, xy: np.ndarray, angle: float, label: str) -> None:
    """Small rectangle centred on xy, rotated along the line, with a label beside it."""
    w, h = 0.42, 0.16
    rect = plt.Rectangle(
        (xy[0] - w / 2, xy[1] - h / 2),
        w,
        h,
        angle=np.degrees(angle),
        rotation_point="center",
        facecolor="white",
        edgecolor=INK,
        lw=1.2,
        zorder=4,
    )
    ax.add_patch(rect)
    normal = np.array([-np.sin(angle), np.cos(angle)])
    if normal[1] < 0 or (abs(normal[1]) < 1e-9 and normal[0] < 0):
        normal = -normal
    if abs(normal[0]) > 0.5:  # vertical resistor: label to the right
        ax.text(
            xy[0] + 0.2, xy[1], label, fontsize=7, color=MUTED, ha="left", va="center", zorder=5
        )
    else:
        t = xy + 0.14 * normal
        ax.text(t[0], t[1], label, fontsize=7, color=MUTED, ha="center", va="bottom", zorder=5)


def _capacitor(ax: Axes, xy: np.ndarray, label: str) -> None:
    """Capacitor from the node down to ground, slightly left of the node."""
    x, y = xy[0] - 0.55, xy[1]
    plate1, plate2, gnd = y - 0.5, y - 0.6, y - 1.0
    ax.plot([xy[0] - R_NODE, x, x], [y, y, plate1], color=INK, lw=1, zorder=1)
    for py in (plate1, plate2):
        ax.plot([x - 0.17, x + 0.17], [py, py], color=INK, lw=2, zorder=2)
    ax.plot([x, x], [plate2, gnd], color=INK, lw=1, zorder=1)
    for i, half in enumerate((0.15, 0.1, 0.05)):
        ax.plot([x - half, x + half], [gnd - i * 0.06] * 2, color=INK, lw=1)
    ax.text(
        x - 0.24, (plate1 + plate2) / 2, label, fontsize=7, color=MUTED, ha="right", va="center"
    )


def _arrow(ax: Axes, tip: np.ndarray, frm: np.ndarray, color: str, label: str) -> None:
    ax.annotate("", tip, frm, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8), zorder=3)
    ax.text(frm[0], frm[1] + 0.05, label, fontsize=7, color=color, ha="center", va="bottom")


def _val(params: dict[str, float] | None, key: str, unit: str) -> str:
    if params is None or key not in params:
        return key
    return f"{key}\n{params[key]:.3g} {unit}"


def draw_network(
    net: Network,
    params: dict[str, float] | None = None,
    zone_names: list[str] | None = None,
    heat_at: dict[int, int] | None = None,
    title: str = "",
    ax: Axes | None = None,
) -> Figure:
    """Draw `net` as an RC circuit.

    zone_names: room names for z0, z1, ... (default z0, z1, ...).
    heat_at: zone -> node the zone's heating enters (default the zone itself; e.g. a floor
    mass for underfloor heating; drawing only, the model always heats the zone).
    """
    pos = _positions(net)
    xs = [p[0] for p in pos.values()]
    if ax is None:
        width = max(4.5, (max(xs) - min(xs)) * 1.15 + 3.5)
        fig, ax = plt.subplots(figsize=(width, 5.4))
    fig = ax.figure
    heat_at = heat_at or {}
    zone_names = zone_names or [net.node(i) for i in range(net.n_zones)]

    # ambient bar on top; zone-zone arcs between the row and the bar
    zone_pairs = [(a, b) for a, b in net.edges if b != AMB and b < net.n_zones]
    max_span = max([b - a for a, b in zone_pairs], default=1)
    y_amb = 1.7 + 0.45 * max(max_span - 1, 0)
    amb_x = [pos[a][0] + (0.12 if a < net.n_zones else 0.75) for a, b in net.edges if b == AMB]
    if amb_x:
        lo, hi = min(amb_x + [0]) - 0.6, max(amb_x + [0]) + 0.6
        ax.plot([lo, hi], [y_amb, y_amb], color=INK, lw=3, solid_capstyle="butt")
        ax.text(hi + 0.15, y_amb, "outdoor air Ta", fontsize=8, va="center", color=INK)

    for a, b in net.edges:
        name = net.edge_name((a, b))
        label = _val(params, name, "K/kW").replace("R_", "R ", 1)
        if b == AMB:
            pa = pos[a]
            if a < net.n_zones:
                x = pa[0] + 0.12
                ax.plot([x, x], [pa[1] + R_NODE, y_amb], color=INK, lw=1, zorder=1)
                _resistor(ax, np.array([x, (pa[1] + R_NODE + y_amb) / 2]), np.pi / 2, label)
            else:  # hidden node: go right, then up between the zones
                x = pa[0] + 0.75
                ax.plot([pa[0] + R_NODE, x, x], [pa[1], pa[1], y_amb], color=INK, lw=1, zorder=1)
                _resistor(ax, np.array([x, pa[1] / 2 - 0.3]), np.pi / 2, label)
            continue
        pa, pb = pos[a], pos[b]
        if b < net.n_zones and b - a > 1:  # non-neighbouring zones: arc above the row
            h = 0.6 + 0.45 * (b - a - 1)
            t = np.linspace(0, 1, 50)
            ctrl = np.array([(pa[0] + pb[0]) / 2, h * 2])
            curve = (
                (1 - t)[:, None] ** 2 * pa
                + 2 * ((1 - t) * t)[:, None] * ctrl
                + t[:, None] ** 2 * pb
            )
            ax.plot(curve[:, 0], curve[:, 1], color=INK, lw=1, zorder=1)
            i = 10  # off the arc centre, where a zone's ambient line may run
            d = curve[i + 1] - curve[i - 1]
            _resistor(ax, curve[i], float(np.arctan2(d[1], d[0])), label)
        else:
            ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=INK, lw=1, zorder=1)
            d = pb - pa
            _resistor(ax, (pa + pb) / 2, float(np.arctan2(d[1], d[0])), label)

    for k, p in pos.items():
        is_zone = k < net.n_zones
        circ = plt.Circle(
            p,
            R_NODE,
            facecolor=ZONE if is_zone else "white",
            edgecolor=ZONE if is_zone else HIDDEN,
            lw=2,
            zorder=5,
        )
        ax.add_patch(circ)
        ax.text(
            p[0],
            p[1],
            net.node(k),
            fontsize=8,
            ha="center",
            va="center",
            zorder=6,
            color="white" if is_zone else HIDDEN,
            weight="bold",
        )
        if is_zone:
            ax.text(
                p[0],
                p[1] + R_NODE + 0.08,
                zone_names[k],
                fontsize=8,
                color=ZONE,
                ha="right",
                va="bottom",
                zorder=6,
            )
        _capacitor(ax, p, _val(params, f"C_{net.node(k)}", "kWh/K").replace("C_", "C ", 1))
        if k in net.solar:
            _arrow(ax, p + np.array([-0.2, 0.22]), p + np.array([-0.85, 0.95]), SOLAR, "Aw·Is")

    for z in range(net.n_zones):
        target = pos[heat_at.get(z, net.heat_node(z))]
        _arrow(
            ax,
            target + np.array([0.22, -0.2]),
            target + np.array([0.9, -0.95]),
            HEAT,
            f"Φh {zone_names[z]}",
        )

    ax.set_aspect("equal")
    ax.axis("off")
    ax.autoscale_view()
    x0, x1 = ax.get_xlim()
    ax.set_xlim(x0 - 0.8, x1 + 1.6)
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    fig.tight_layout()
    return fig
