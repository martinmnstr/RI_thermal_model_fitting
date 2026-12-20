"""RC networks as linear continuous-time state-space models.

A network has `n_zones` observed nodes (zone air temperatures, one heating input each)
and `n_hidden` unobserved nodes (thermal masses). Every node has a capacitance C.
Edges are thermal resistances between two nodes or between a node and ambient (AMB).
Solar gain Aw * Ps enters the nodes listed in `solar`.

Units: degC, kW, kW/m2, hours; R in K/kW, C in kWh/K, Aw in m2.
Inputs u = [Ta, Ps, Ph_z0, ..., Ph_z{m-1}].
SDE per node k: C_k dT_k = (sum of heat flows into k) dt + C_k sigma_k dW_k,
i.e. sigma_k is in K/sqrt(h). Observation: y_i = T_zi + N(0, e_zi^2).

Optional disturbance states (unknown inputs such as internal gains and ventilation),
appended after the nodes, unobserved and started at 0:
- "rw": one random walk d_zi [kW] per zone, dd_zi = sd_zi dW, entering zone i's air node
  (dT_zi gets + d_zi / C_zi). Params sd_zi [kW/sqrt(h)]. A forecast holds d constant.
- "ou": as rw, but decaying (Ornstein-Uhlenbeck): dd_zi = -d_zi / tau_ou dt + sou_zi dW,
  so a forecast lets a detected disturbance fade back to 0. One shared time constant
  tau_ou [h] for the house (fewer params, better identified than one per room), noise
  sou_zi [kW/sqrt(h)] per zone.
- "osc": two house-level damped harmonic oscillators (24 h and 12 h, 2 states each):
  d[a, b] = [[-lam, -w], [w, -lam]] [a, b] dt + sqrt(2 lam) dW. The noise is tied to the
  damping so that a and b have stationary variance 1 (otherwise the noise and the gains
  are redundant); lam_oP [1/h] sets how fast amplitude and phase drift (coherence time
  1/lam). State a enters every zone's air node with gain go_oP_zi [kW] (dT_zi gets
  + go_oP_zi * a / C_zi), i.e. go is the RMS amplitude of that disturbance in zone i.
Each kind applies to all zones ("rw") or to selected ones ("rw@z1", "osc@z0"; osc: the
oscillators stay shared, only the listed zones get a gain go). Params and states exist
only for the selected zones.

Optional deterministic input elements (`augment`, no extra states; same "kind" / "kind@zi"
selection), extra input columns after Ph that enter zone i's air node:
- "four": periodic heat gain q_zi(t) = sum_P fa<P>_zi sin(2 pi t/P) + fb<P>_zi cos(...),
  P = 24, 12 h, t = hour of day [kW, signed]. Inputs clk_s24, clk_c24, clk_s12, clk_c12.
- "cond": scheduled conductance to ambient (ventilation, windows) H_zi(t) (Ta - T_zi) with
  H_zi(t) = H_SCALE softplus(hc0_zi + sum_P ha<P>_zi sin + hb<P>_zi cos) >= 0 [kW/K].
  T_zi is the measured room temperature (input cond_zi, linearised: the model stays
  LTI with a time-varying input); in k-step forecasts it is held at its value at the
  forecast origin (`rcfit.augment`). Uses the clock inputs as well.
- "condp": peak-only cond: as cond, but the constant hc0 is not fitted and fixed at
  `CONDP_HC0` (H ~ 0 W/K), so H_zi(t) = H_SCALE softplus(CONDP_HC0 + sum_P pa<P>_zi sin
  + pb<P>_zi cos). The Fourier part has zero daily mean, so the daily minimum of H is at
  most H_SCALE softplus(CONDP_HC0) (0.12 W/K): it can add conductance at certain times of
  day but cannot replace the envelope conductance. Input condp_zi (as cond_zi).
- "xw": gains gx<k>_zi [kW per feature unit, signed] of the known weather features
  `XW_FEATURES` (shared input columns xw_<name>, `rcfit.augment.augment_inputs`): solar
  aperture modulated by the time of day (Ps x sin / cos of 24 / 12 h), linear Ta coupling,
  infiltration wind x (Ta - 21) / 10, wind, one (constant gain). No state, no measured room temperature.
- "pg": extra gain gpg_zi (signed) of the heating power Ph_zi entering the zone air node
  (on top of the heating node of the zone): unknown split / convective fraction of Ph.
- "rh", "tset": measured room humidity / set point (standardised inputs rh_zi, tset_zi)
  with a fitted signed gain grh_zi, gts_zi [kW per standard deviation].
- "nbr": conductance 1 / Rn_zi [K/kW] from zone i to a measured temperature Tn (input
  column "Tn", shared), e.g. a neighbouring room that is not modelled; like Ta it is a
  known input over the forecast horizon.
- "mlp", "mlph" (neural input, `rcfit.augment.mlp_outputs`): one house-level MLP of
  time of day, time of week, Ta and Ps gives a heat gain q_zi(t) [kW] per "mlp" zone
  (input mlp_zi) and a conductance H_zi(t) >= 0 [kW/K] per "mlph" zone, which acts as
  cond (input mlph_zi = measured room temperature, held in forecasts). Weights are
  params nn_w<l>_<a>_<b>, nn_b<l>_<b> (signed, no weight sharing with four / cond).
  Inputs clk_s24 .. clk_c12 and clk_s168, clk_c168 (week; phase arbitrary).
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

AMB = -1
DISTURB = ("rw", "ou", "osc")  # state order: rw, ou, osc
OSC_PERIODS = (24, 12)  # h
AUGMENT = (
    "four",
    "cond",
    "condp",
    "rh",
    "tset",
    "nbr",
    "mlp",
    "mlph",
    "xw",
    "pg",
)  # inputs: clock, kinds, Tn
FOURIER_PERIODS = (24, 12)  # h, harmonics of the time of day in four and cond
H_SCALE = 0.05  # kW/K, scale of the cond conductance (softplus(0) * H_SCALE = 35 W/K)
CONDP_HC0 = -6.0  # fixed softplus offset of condp (H_SCALE softplus(-6) = 0.12 W/K)
PHYSICAL = ("C", "R", "Aw")  # parameter types of the physical RC structure
# xw: house-level known weather features (columns xw_<name>, scripts may reassign the tuple
# before building networks; at most `augment.MAX_XW`): Ps and Ps x time of day (solar
# aperture that varies with the sun position), Ta, wind x (Ta - 21) / 10 (infiltration with
# a fixed indoor temperature), the wind speed and "one" (a constant heat gain per room)
XW_FEATURES = ("Ps", "Pss24", "Psc24", "Pss12", "Psc12", "Ta", "windT", "wind")
NN_LAYERS = (8, 16, 16)  # mlp: features (6 clock, Ta, Ps), hidden widths (tanh)
# mlp input features and their widths; scripts may reassign NN_FEATURES (input ablation,
# e.g. explore_16b); "rh", "tset": room means of the standardised measured humidity / set
# point (inputs nnx_rh, nnx_tset). The default gives NN_LAYERS.
NN_FEATURES = ("day", "week", "Ta", "Ps")
NN_WIDTH = {"day": 4, "week": 2, "Ta": 1, "Ps": 1, "rh": 1, "tset": 1}


def nn_layers() -> tuple[int, ...]:
    """NN_LAYERS with the input width of the current NN_FEATURES."""
    return (sum(NN_WIDTH[f] for f in NN_FEATURES), *NN_LAYERS[1:])


def mlp_names(n_out: int) -> tuple[str, ...]:
    """Weight names nn_w<l>_<a>_<b> (input a -> output b of layer l) and biases nn_b<l>_<b>
    of the mlp element (layers `nn_layers()`, then n_out outputs)."""
    sizes = (*nn_layers(), n_out)
    out = ()
    for k, (a, b) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        out += tuple(f"nn_w{k}_{i}_{j}" for i in range(a) for j in range(b))
        out += tuple(f"nn_b{k}_{j}" for j in range(b))
    return out


@dataclass(frozen=True)
class Network:
    n_zones: int
    n_hidden: int = 0
    edges: tuple[tuple[int, int], ...] = ()  # (a, b), a < b, or (a, AMB)
    solar: tuple[int, ...] = ()
    heat: tuple[int, ...] = ()  # node receiving zone i's heating; () = each zone itself
    disturb: tuple[str, ...] = ()  # disturbance states: "rw", "rw@z1", ... (module doc)
    augment: tuple[str, ...] = ()  # input elements: "four", "cond@z0", ... (module doc)

    def __post_init__(self) -> None:
        zs = {f"z{i}" for i in range(self.n_zones)}
        for entries, kinds in ((self.disturb, DISTURB), (self.augment, AUGMENT)):
            for x in entries:
                kind, _, z = x.partition("@")
                assert kind in kinds and (not z or z in zs), f"unknown element {x!r}"

    def zones_of(self, kind: str) -> tuple[int, ...]:
        """Zones that disturbance or input element `kind` applies to (ascending)."""
        entries = (*self.disturb, *self.augment)
        if kind in entries:
            return tuple(range(self.n_zones))
        return tuple(i for i in range(self.n_zones) if f"{kind}@z{i}" in entries)

    def heat_node(self, i: int) -> int:
        """Node that zone i's heating enters (e.g. a floor mass for underfloor heating)."""
        return self.heat[i] if self.heat else i

    @property
    def n_nodes(self) -> int:
        """Thermal nodes (zones + hidden), the first n_nodes states."""
        return self.n_zones + self.n_hidden

    @property
    def n_disturb(self) -> int:
        """Disturbance states after the nodes: rw, ou (one per selected zone each), osc
        (2 per period if any zone has it)."""
        n_osc = 2 * len(OSC_PERIODS) * bool(self.zones_of("osc"))
        return len(self.zones_of("rw")) + len(self.zones_of("ou")) + n_osc

    @property
    def n_states(self) -> int:
        return self.n_nodes + self.n_disturb

    def node(self, k: int) -> str:
        if k == AMB:
            return "amb"
        return f"z{k}" if k < self.n_zones else f"h{k - self.n_zones}"

    def edge_name(self, edge: tuple[int, int]) -> str:
        return f"R_{self.node(edge[0])}_{self.node(edge[1])}"

    @property
    def params(self) -> tuple[str, ...]:
        nodes = range(self.n_nodes)
        zs = [self.node(i) for i in range(self.n_zones)]
        out = (
            *(f"C_{self.node(k)}" for k in nodes),
            *(self.edge_name(e) for e in self.edges),
            *(f"Aw_{self.node(k)}" for k in self.solar),
            *(f"sigma_{self.node(k)}" for k in nodes),
            *(f"e_{z}" for z in zs),
        )
        sel = {k: [zs[i] for i in self.zones_of(k)] for k in (*DISTURB, *AUGMENT)}
        out += tuple(f"sd_{z}" for z in sel["rw"])
        if sel["ou"]:
            out += ("tau_ou", *(f"sou_{z}" for z in sel["ou"]))
        if sel["osc"]:
            for P in OSC_PERIODS:
                out += (f"lam_o{P}", *(f"go_o{P}_{z}" for z in sel["osc"]))
        for z in sel["four"]:
            out += tuple(f"f{ab}{P}_{z}" for P in FOURIER_PERIODS for ab in "ab")
        for z in sel["cond"]:
            out += (f"hc0_{z}", *(f"h{ab}{P}_{z}" for P in FOURIER_PERIODS for ab in "ab"))
        for z in sel["condp"]:
            out += tuple(f"p{ab}{P}_{z}" for P in FOURIER_PERIODS for ab in "ab")
        for z in sel["xw"]:
            out += tuple(f"gx{k}_{z}" for k in range(len(XW_FEATURES)))
        out += tuple(f"gpg_{z}" for z in sel["pg"])
        out += tuple(f"grh_{z}" for z in sel["rh"])
        out += tuple(f"gts_{z}" for z in sel["tset"])
        out += tuple(f"Rn_{z}" for z in sel["nbr"])
        if sel["mlp"] or sel["mlph"]:
            out += mlp_names(len(sel["mlp"]) + len(sel["mlph"]))
        return out

    @property
    def inputs(self) -> tuple[str, ...]:
        """Input columns of u: Ta, Ps, Ph per zone, then the augment inputs (module doc)."""
        out = ("Ta", "Ps", *(f"Ph_{self.node(i)}" for i in range(self.n_zones)))
        nn = bool(self.zones_of("mlp") or self.zones_of("mlph"))
        if any(self.zones_of(k) for k in ("four", "cond", "condp")) or nn:
            out += tuple(f"clk_{sc}{P}" for P in FOURIER_PERIODS for sc in "sc")
        if nn:
            out += ("clk_s168", "clk_c168")
            out += tuple(f"nnx_{f}" for f in NN_FEATURES if f in ("rh", "tset"))
        if self.zones_of("xw"):
            out += tuple(f"xw_{f}" for f in XW_FEATURES)
        for kind in ("cond", "condp", "rh", "tset", "mlp", "mlph"):
            out += tuple(f"{kind}_{self.node(i)}" for i in self.zones_of(kind))
        if self.zones_of("nbr"):
            out += ("Tn",)
        return out

    def describe(self) -> str:
        edges = ", ".join(f"{self.node(a)}-{self.node(b)}" for a, b in self.edges)
        solar = ", ".join(self.node(k) for k in self.solar)
        out = f"{self.n_zones} zones, {self.n_hidden} hidden | edges: {edges} | solar: {solar}"
        if self.heat:
            out += " | heat: " + ", ".join(
                f"{self.node(i)}->{self.node(self.heat_node(i))}" for i in range(self.n_zones)
            )
        if self.disturb:
            out += " | disturb: " + ",".join(self.disturb)
        if self.augment:
            out += " | augment: " + ",".join(self.augment)
        return out


def parse_network(
    n_zones: int, edges: list[str], solar: list[str], heat: dict[str, str] | None = None
) -> Network:
    """Network from node names, e.g. edges ["z0-amb", "z0-z1", "z0-h0"], solar ["z0"].

    heat: optional zone -> node for the heating input, e.g. {"z0": "h0"} (floor heating).
    """
    heat = heat or {}
    names = {n for e in edges for n in e.split("-")} | set(solar) | set(heat.values())
    n_hidden = sum(n.startswith("h") for n in names)

    def idx(name: str) -> int:
        if name == "amb":
            return AMB
        return int(name[1:]) + (n_zones if name.startswith("h") else 0)

    pairs = tuple(edge(*map(idx, e.split("-"))) for e in edges)
    heat_nodes = tuple(idx(heat.get(f"z{i}", f"z{i}")) for i in range(n_zones)) if heat else ()
    return Network(n_zones, n_hidden, pairs, tuple(idx(k) for k in solar), heat_nodes)


def network_from_dict(d: dict) -> Network:
    """Inverse of dataclasses.asdict, also after a JSON round trip (lists for tuples)."""
    return Network(
        d["n_zones"],
        d["n_hidden"],
        tuple(tuple(e) for e in d["edges"]),
        tuple(d["solar"]),
        tuple(d.get("heat", ())),
        tuple(d.get("disturb", ())),
        tuple(d.get("augment", ())),
    )


def edge(a: int, b: int) -> tuple[int, int]:
    """Canonical edge: ambient last, otherwise ascending."""
    if a == AMB or b == AMB:
        return (max(a, b), AMB)
    return (min(a, b), max(a, b))


# Single-zone reference models (step 2)
R1C1 = Network(1, 0, ((0, AMB),), (0,))
TITE = Network(1, 1, ((0, 1), (1, AMB)), (0,))  # 2R2C, Bacher & Madsen 2011
MODELS = {"1R1C": R1C1, "2R2C": TITE}


def system(net: Network, p: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
    """Continuous-time matrices A (n, n), B (n, 2 + m) and diffusion sigma (n,)."""
    n, m = net.n_nodes, net.n_zones
    nodes = range(n)
    dtype = p[f"C_{net.node(0)}"].dtype
    C = torch.stack([p[f"C_{net.node(k)}"] for k in nodes])
    G = torch.zeros(n, n, dtype=dtype)  # conductances between nodes
    g_amb = torch.zeros(n, dtype=dtype)
    for a, b in net.edges:
        g = 1 / p[net.edge_name((a, b))]
        if b == AMB:
            g_amb = g_amb.index_put((torch.tensor([a]),), g.reshape(1), accumulate=True)
        else:
            idx = (torch.tensor([a, b]), torch.tensor([b, a]))
            G = G.index_put(idx, g.repeat(2), accumulate=True)
    g_nbr = torch.zeros(n, dtype=dtype)  # to the measured temperature Tn ("nbr")
    for i in net.zones_of("nbr"):
        g_nbr = g_nbr.index_put((torch.tensor([i]),), 1 / p[f"Rn_{net.node(i)}"].reshape(1))
    A = (G - torch.diag(G.sum(1) + g_amb + g_nbr)) / C[:, None]
    aw = torch.zeros(n, dtype=dtype)
    if net.solar:
        aw_vals = torch.stack([p[f"Aw_{net.node(k)}"] for k in net.solar])
        aw = aw.index_put((torch.tensor(net.solar),), aw_vals)
    heat = torch.zeros(n, m, dtype=dtype)
    for i in range(m):
        heat[net.heat_node(i), i] = 1.0
    for i in net.zones_of("pg"):  # extra share of Ph_i straight into the air node
        heat = heat.index_put((torch.tensor([i]), torch.tensor([i])),
                              p[f"gpg_{net.node(i)}"].reshape(1), accumulate=True)  # fmt: skip
    B = torch.cat([g_amb[:, None], aw[:, None], heat], dim=1) / C[:, None]
    if net.augment:
        B = torch.cat([B, _augment_columns(net, p, C, g_nbr)], dim=1)
    sigma = torch.stack([p[f"sigma_{net.node(k)}"] for k in nodes])
    if net.disturb:
        A, B, sigma = _add_disturbances(net, p, A, B, sigma, C[:m])
    return A, B, sigma


def _augment_columns(net: Network, p: dict[str, Tensor], C: Tensor, g_nbr: Tensor) -> Tensor:
    """B columns (n_nodes, q - 2 - m) of the augment inputs (see `Network.inputs`)."""
    names = net.inputs[2 + net.n_zones :]
    cols = C.new_zeros(net.n_nodes, len(names))
    for i in net.zones_of("four"):
        z = net.node(i)
        for P in FOURIER_PERIODS:
            for ab, sc in (("a", "s"), ("b", "c")):
                j = names.index(f"clk_{sc}{P}")
                cols = cols.index_put((torch.tensor([i]), torch.tensor([j])),
                                      p[f"f{ab}{P}_{z}"].reshape(1))  # fmt: skip
    for i in net.zones_of("xw"):
        z = net.node(i)
        for k, f in enumerate(XW_FEATURES):
            cols = cols.index_put((torch.tensor([i]), torch.tensor([names.index(f"xw_{f}")])),
                                  p[f"gx{k}_{z}"].reshape(1))  # fmt: skip
    for kind, gain in (("cond", None), ("condp", None), ("rh", "grh"), ("tset", "gts"),
                       ("mlp", None), ("mlph", None)):  # fmt: skip
        for i in net.zones_of(kind):
            z = net.node(i)
            g = C.new_ones(1) if gain is None else p[f"{gain}_{z}"].reshape(1)
            cols = cols.index_put(
                (torch.tensor([i]), torch.tensor([names.index(f"{kind}_{z}")])), g
            )
    if "Tn" in names:
        cols = cols.index_put((torch.arange(net.n_nodes), torch.tensor(names.index("Tn"))), g_nbr)
    return cols / C[:, None]


def _add_disturbances(
    net: Network, p: dict[str, Tensor], A: Tensor, B: Tensor, sigma: Tensor, C_zone: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Append the disturbance states of `net` (see module doc) to A, B and sigma."""
    n, m = net.n_nodes, net.n_zones
    eye = torch.eye(m, dtype=A.dtype)
    blocks, drive, sig = [], [], []  # per kind: own dynamics, effect on the zones, noise
    if rw := net.zones_of("rw"):
        blocks.append(A.new_zeros(len(rw), len(rw)))
        drive.append(eye[:, list(rw)])
        sig.append(torch.stack([p[f"sd_{net.node(i)}"] for i in rw]))
    if ou := net.zones_of("ou"):
        blocks.append(-torch.eye(len(ou), dtype=A.dtype) / p["tau_ou"])
        drive.append(eye[:, list(ou)])
        sig.append(torch.stack([p[f"sou_{net.node(i)}"] for i in ou]))
    if osc := net.zones_of("osc"):
        for P in OSC_PERIODS:
            lam = p[f"lam_o{P}"]
            w = lam.new_tensor(2 * math.pi / P)
            blocks.append(torch.stack([torch.stack([-lam, -w]), torch.stack([w, -lam])]))
            g = A.new_zeros(m).index_put(
                (torch.tensor(osc),), torch.stack([p[f"go_o{P}_{net.node(i)}"] for i in osc])
            )
            drive.append(torch.stack([g, torch.zeros_like(g)], 1))  # state a drives
            sig.append(torch.sqrt(2 * lam).repeat(2))
    nd = net.n_disturb
    D = torch.block_diag(*blocks)
    top = torch.cat([torch.cat(drive, 1) / C_zone[:, None], A.new_zeros(n - m, nd)])
    A = torch.cat([torch.cat([A, top], 1), torch.cat([A.new_zeros(nd, n), D], 1)])
    B = torch.cat([B, B.new_zeros(nd, B.shape[1])])
    return A, B, torch.cat([sigma, *sig])


def discretize(A: Tensor, B: Tensor, sigma: Tensor, dt: float) -> tuple[Tensor, Tensor, Tensor]:
    """Exact zero-order-hold discretization: x+ = Ad x + Bd u + w, w ~ N(0, Qd).

    Qd via Van Loan's method for diffusion diag(sigma)^2 (as ctsmTMB "lkf"), but on a
    substep h = dt / 2^s with |A|_1 h <= 1, then doubled s times:
    Qd(2h) = Qd(h) + Ad(h) Qd(h) Ad(h)^T. Van Loan over the full dt contains exp(-A dt),
    which overflows for fast modes (tau << dt) and made Qd and its gradient wrong
    (notes/12_qd_gradient.md). Leading batch dims (candidates in `rcfit.batch`) are allowed.
    """
    n, q = B.shape[-2:]
    lead = A.shape[:-2]
    top = torch.cat([A, B], dim=-1)
    F = torch.matrix_exp(torch.cat([top, A.new_zeros(*lead, q, n + q)], dim=-2) * dt)
    Ad, Bd = F[..., :n, :n], F[..., :n, n:]
    norm = float(torch.linalg.matrix_norm(A.detach(), ord=1).max()) * dt
    s = math.ceil(math.log2(norm)) if math.isfinite(norm) and norm > 1 else 0
    Qc = torch.diag_embed(sigma**2)
    M = torch.cat(
        [torch.cat([-A, Qc], dim=-1), torch.cat([torch.zeros_like(A), A.mT], dim=-1)], dim=-2
    )
    E = torch.matrix_exp(M * (dt / 2**s))
    Ah = E[..., n:, n:].mT
    Qd = Ah @ E[..., :n, n:]
    for _ in range(s):
        Qd = Qd + Ah @ Qd @ Ah.mT
        Ah = Ah @ Ah
    return Ad, Bd, 0.5 * (Qd + Qd.mT)


def discrete_system(
    net: Network, p: dict[str, Tensor], dt: float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Ad, Bd, Qd and observation noise variances r (m,)."""
    Ad, Bd, Qd = discretize(*system(net, p), dt)
    r = torch.stack([p[f"e_{net.node(i)}"] for i in range(net.n_zones)]) ** 2
    return Ad, Bd, Qd, r


def drift_equations(net: Network) -> list[str]:
    """ctsmTMB system formulas, one per node (states are named T<node>)."""
    if net.disturb or net.augment:
        raise NotImplementedError("ctsm export of disturbance states and input elements")
    eqs = []
    for k in range(net.n_states):
        nk = net.node(k)
        flows = []
        for a, b in net.edges:
            if k not in (a, b):
                continue
            other = "Ta" if b == AMB else f"T{net.node(b if a == k else a)}"
            flows.append(f"({other} - T{nk})/{net.edge_name((a, b))}")
        if k in net.solar:
            flows.append(f"Aw_{nk}*Ps")
        flows += [f"Ph{net.node(i)}" for i in range(net.n_zones) if net.heat_node(i) == k]
        heat = " + ".join(flows) if flows else "0"
        eqs.append(f"dT{nk} ~ ({heat})/C_{nk}*dt + sigma_{nk}*dw{nk}")
    return eqs
