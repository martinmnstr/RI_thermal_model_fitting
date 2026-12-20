"""Start values for fitting: generic or from a daily energy signature of the training data.

Signature per zone i (daily means): Ph_i = UA_i (T_i - Ta) - gA_i * I_glob, least squares
without intercept. UA_i gives the zone's total conductance to ambient, gA_i its solar
aperture. These are then spread over the network's edges and nodes with fixed rules of
thumb (shares below); only the start of the optimisation depends on them.
"""

import numpy as np

from rcfit.augment import AUGMENT_INIT, mlp_init
from rcfit.models import AMB, Network

TAU_H = 50.0  # assumed time constant [h] for C = tau * UA (start value only)
AIR_SHARE = 0.1  # share of C on the air node when the zone has hidden masses
INNER_R = 0.2  # zone-mass resistance as a fraction of 1/UA (floor, envelope inner side)
ZONE_COUPLING = 2.0  # zone-zone resistance = ZONE_COUPLING / mean UA (weak coupling)
# disturbance states (rcfit.models; units kW/sqrt(h), h, kW/sqrt(h), 1/h, kW): small noise
# and gains, so a fit starts close to the model without them
DISTURB_INIT = {"sd": 0.05, "tau": 3.0, "sou": 0.05, "lam": 1 / 48, "go": 0.05}
DISTURB_INIT |= AUGMENT_INIT  # input elements (rcfit.augment): no effect at the start
DISTURB_INIT["Rn"] = 30.0  # K/kW, weak coupling to a measured neighbour (33 W/K)


def daily_signature(y: np.ndarray, u: np.ndarray, dt: float) -> list[dict]:
    """UA [kW/K], gA [m2] and R2 per zone from daily means of y (T, m), u = [Ta, Ps, Ph...]."""
    steps = int(round(24 / dt))
    n_days = len(y) // steps
    out = []
    for i in range(y.shape[1]):
        cut = slice(0, n_days * steps)
        dT = np.nanmean((y[cut, i] - u[cut, 0]).reshape(n_days, steps), axis=1)
        q = u[cut, 2 + i].reshape(n_days, steps).mean(axis=1)
        sol = u[cut, 1].reshape(n_days, steps).mean(axis=1)
        ok = np.isfinite(dT) & np.isfinite(q) & np.isfinite(sol)
        X = np.column_stack([dT[ok], -sol[ok]])
        coef, *_ = np.linalg.lstsq(X, q[ok], rcond=None)
        ss = ((q[ok] - q[ok].mean()) ** 2).sum()
        r2 = 1 - ((q[ok] - X @ coef) ** 2).sum() / ss if ss > 0 else np.nan
        out.append({"UA": float(coef[0]), "gA": float(coef[1]), "r2": float(r2)})
    return out


def signature_init(
    net: Network, y: np.ndarray, u: np.ndarray, dt: float, tau_h: float = TAU_H
) -> tuple[dict[str, float], list[dict]]:
    """Start values for every parameter of `net` from the daily signature of (y, u).

    Zones with an implausible signature (UA <= 0) get the mean UA of the others (or
    0.1 kW/K); gA <= 0 is replaced by 1 m2.
    """
    sig = daily_signature(y, u, dt)
    good = [s["UA"] for s in sig if s["UA"] > 0]
    ua_default = float(np.mean(good)) if good else 0.1
    ua = [s["UA"] if s["UA"] > 0 else ua_default for s in sig]
    ga = [s["gA"] if s["gA"] > 0 else 1.0 for s in sig]
    m = net.n_zones

    def nbrs(k: int) -> list[int]:
        return [b if a == k else a for a, b in net.edges if k in (a, b)]

    # each hidden node belongs to the first zone it touches (else zone 0)
    owner = {}
    for h in range(m, net.n_nodes):
        zs = [k for k in nbrs(h) if 0 <= k < m]
        owner[h] = zs[0] if zs else 0
    hidden_of = {i: [h for h, z in owner.items() if z == i] for i in range(m)}

    p: dict[str, float] = {}
    for i in range(m):
        c_tot = tau_h * ua[i]
        hs = hidden_of[i]
        p[f"C_z{i}"] = c_tot * (AIR_SHARE if hs else 1.0)
        for h in hs:
            p[f"C_{net.node(h)}"] = c_tot * (1 - AIR_SHARE) / len(hs)
    for a, b in net.edges:
        name = net.edge_name((a, b))
        if b == AMB:
            i = a if a < m else owner[a]
            # paths from zone i to ambient share its UA; inner part of a wall path is small
            n_paths = sum(1 for x, y_ in net.edges if y_ == AMB and (x == i or owner.get(x) == i))
            share = 1.0 / max(n_paths, 1)
            p[name] = (1 - INNER_R) / (ua[i] * share) if a >= m else 1 / (ua[i] * share)
        elif b < m:  # zone - zone
            p[name] = ZONE_COUPLING / float(np.mean([ua[a], ua[b]]))
        else:  # zone - hidden or hidden - hidden
            i = a if a < m else owner[a]
            p[name] = INNER_R / ua[i]
    for k in net.solar:
        i = k if k < m else owner[k]
        p[f"Aw_{net.node(k)}"] = ga[i] * (1.0 if k < m else 0.1)
    for k in range(net.n_nodes):
        p[f"sigma_{net.node(k)}"] = 0.1 if k < m else 0.05
    for i in range(m):
        p[f"e_z{i}"] = 0.05
    return with_disturbance_defaults(net, p), sig


def with_disturbance_defaults(net: Network, params: dict[str, float]) -> dict[str, float]:
    """params (e.g. of the same structure without disturbances) completed with
    `DISTURB_INIT` for the disturbance and augment parameters of `net`, in net.params
    order."""
    nn = mlp_init(net)
    p = {k: params.get(k, nn.get(k, DISTURB_INIT.get(k.split("_")[0]))) for k in net.params}
    missing = [k for k, v in p.items() if v is None]
    assert not missing, f"no start values for {missing}"
    return p
