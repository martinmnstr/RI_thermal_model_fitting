"""Per-room disturbance selection and deterministic input elements (rcfit.augment)."""

import math
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from rcfit import models
from rcfit.augment import apply_inputs, augment_inputs
from rcfit.evaluate import kstep_forecasts, kstep_rmse
from rcfit.fit import fit_ml, kstep_loss, loss_value, nll
from rcfit.init import with_disturbance_defaults
from rcfit.kalman import make_windows, to_tensors
from rcfit.models import (
    discrete_system,
    discretize,
    network_from_dict,
    parse_network,
    system,
)
from rcfit.simulate import make_inputs, simulate

DT = 0.5
TWO = parse_network(2, ["z0-amb", "z1-amb", "z0-z1"], ["z0", "z1"])
TRUE = dict(
    C_z0=2.0, C_z1=1.5, R_z0_amb=8.0, R_z1_amb=10.0, R_z0_z1=2.0, Aw_z0=3.0, Aw_z1=2.0,
    sigma_z0=0.05, sigma_z1=0.05, e_z0=0.03, e_z1=0.03,
)  # fmt: skip
TR = slice(0, int(14 * 24 / DT))
TE = slice(int(14 * 24 / DT), None)


def tensors(p: dict) -> dict:
    return {k: torch.tensor(v, dtype=torch.float64) for k, v in p.items()}


def with_columns(net, u, y):
    hour = (np.arange(len(u)) * DT) % 24
    return np.hstack([u, augment_inputs(net, y, hour)])


def test_per_room_disturbances_give_the_expected_blocks():
    net = replace(TWO, disturb=("rw@z1", "ou@z0", "osc@z1"))
    assert net.n_states == 2 + 1 + 1 + 4
    assert network_from_dict(json_round(asdict(net))) == net
    full = with_disturbance_defaults(net, TRUE)
    assert "sd_z0" not in full and "sou_z1" not in full and "go_o24_z0" not in full
    A = system(net, tensors(full))[0]
    c = torch.tensor([2.0, 1.5], dtype=torch.float64)
    assert torch.allclose(A[:2, 2], torch.tensor([0.0, 1 / 1.5]).double())  # rw -> z1
    assert torch.allclose(A[:2, 3], torch.tensor([1 / 2.0, 0.0]).double())  # ou -> z0
    assert torch.allclose(A[:2, 4], torch.tensor([0.0, 0.05]).double() / c)  # osc24 a
    assert torch.all(A[:2, [5, 7]] == 0)  # oscillator b states drive nothing
    # all rooms listed one by one = the all-rooms form
    one = replace(TWO, disturb=("rw", "osc"))
    each = replace(TWO, disturb=("rw@z0", "rw@z1", "osc@z0", "osc@z1"))
    p = tensors(with_disturbance_defaults(one, TRUE))
    assert one.params == each.params
    assert all(torch.equal(a, b) for a, b in zip(system(one, p), system(each, p), strict=True))


def json_round(d: dict) -> dict:
    import json

    return json.loads(json.dumps(d))


def test_elements_at_their_start_values_leave_the_loss_unchanged():
    u = make_inputs(6, 2, DT, 3)
    _, y = simulate(TWO, TRUE, u, DT, seed=4)
    base = (nll(TWO, TRUE, y, u, DT), loss_value(TWO, TRUE, y, u, DT, "kstep_w", warmup=48))
    net = replace(TWO, augment=("four", "rh@z1", "tset@z0"))
    assert network_from_dict(json_round(asdict(net))) == net
    hour = (np.arange(len(u)) * DT) % 24
    ux = np.hstack([u, augment_inputs(net, y, hour, rh=y + 30, tset=y - 1)])
    p = with_disturbance_defaults(net, TRUE)  # coefficients 0
    aug = (nll(net, p, y, ux, DT), loss_value(net, p, y, ux, DT, "kstep_w", warmup=48))
    assert aug == pytest.approx(base, rel=1e-12)


def gain(t: np.ndarray) -> np.ndarray:
    """Unknown heat gain of zone 0 [kW]: 24 h sine, 0.6 kW amplitude, peak at 14:00."""
    return 0.6 * np.sin(2 * np.pi * (t - 8) / 24)


def test_four_recovers_a_daily_sinusoidal_gain():
    u = make_inputs(21, 2, DT, 1)
    t = np.arange(len(u)) * DT
    ut = u.copy()
    ut[:, 2] += gain(t)
    _, y = simulate(TWO, TRUE, ut, DT, seed=2)
    net = replace(TWO, augment=("four",))
    ux = with_columns(net, u, y)
    res = fit_ml(net, y[TR], ux[TR], with_disturbance_defaults(net, TRUE), dt=DT,
                 bounds="wide", max_iter=100)  # fmt: skip
    p = res.params
    a, b = p["fa24_z0"], p["fb24_z0"]  # q = a sin(wt) + b cos(wt) = 0.6 sin(w (t - 8))
    w = 2 * np.pi / 24
    assert math.hypot(a, b) == pytest.approx(0.6, rel=0.15)
    assert math.atan2(b, a) == pytest.approx(-8 * w, abs=0.15)
    assert math.hypot(p["fa24_z1"], p["fb24_z1"]) < 0.1
    assert math.hypot(p["fa12_z0"], p["fb12_z0"]) < 0.1


def airing_data(n_days: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """y of TWO with window airing in z1: H = 0.4 kW/K to ambient 7-9 h and 18-19 h
    (state-dependent, exactly discretised per step); u without it."""
    u = make_inputs(n_days, 2, DT, seed)
    hour = (np.arange(len(u)) * DT) % 24
    H = np.where(((hour >= 7) & (hour < 9)) | ((hour >= 18) & (hour < 19)), 0.4, 0.0)
    A, B, sigma = system(TWO, tensors(TRUE))
    sysd = {}
    for h in np.unique(H):
        Ah, Bh = A.clone(), B.clone()
        Ah[1, 1] -= h / TRUE["C_z1"]
        Bh[1, 0] += h / TRUE["C_z1"]
        Ad, Bd, Qd = (x.numpy() for x in discretize(Ah, Bh, sigma, DT))
        sysd[h] = (Ad, Bd, np.linalg.cholesky(Qd + 1e-12 * np.eye(2)))
    rng = np.random.default_rng(seed + 1)
    x, xs = np.full(2, 20.0), np.empty((len(u), 2))
    for k in range(len(u)):
        xs[k] = x
        Ad, Bd, L = sysd[H[k]]
        x = Ad @ x + Bd @ u[k] + L @ rng.normal(size=2)
    return xs + rng.normal(size=xs.shape) * 0.03, u


def test_cond_improves_forecasts_with_scheduled_airing():
    y, u = airing_data(21, 5)
    errs = {}
    for aug in ((), ("cond",)):
        net = replace(TWO, augment=aug)
        ux = with_columns(net, u, y)
        res = fit_ml(net, y[TR], ux[TR], with_disturbance_defaults(net, TRUE), dt=DT,
                     bounds="wide", max_iter=100, loss="kstep_w", chunk=7 * 48, warmup=48,
                     kstep_horizon=24, kstep_stride=4)  # fmt: skip
        errs[aug] = kstep_rmse(net, res.params, y[TE], ux[TE], DT, [4], warmup=48)[4]
    assert errs[("cond",)] < 0.7 * errs[()], errs


def test_cond_forecasts_hold_the_room_temperature_of_the_origin():
    y, u = airing_data(6, 7)
    net = replace(TWO, augment=("cond@z1",))
    ux = with_columns(net, u, y)
    p = {**with_disturbance_defaults(net, TRUE), "hc0_z1": 1.0, "ha24_z1": -1.0}
    w = 48
    # vectorised and loop k-step losses agree
    pt = tensors(p)
    data = apply_inputs(net, pt, to_tensors(make_windows(y, ux), net.n_states))
    sysd = discrete_system(net, pt, DT)
    with torch.no_grad():
        scan, loop = (float(kstep_loss(*sysd, data, 12, 1, w, scan=s)) for s in (True, False))
    assert scan == pytest.approx(loop, rel=1e-9)
    # a forecast made at t does not change if later room temperatures change
    s0, f0 = kstep_forecasts(net, p, y[:120], ux[:120], DT, [8], warmup=w)
    y2, ux2 = y.copy()[:120], ux.copy()[:120]
    y2[w + 1 :] += 5.0
    ux2[:, -1] = with_columns(net, u[:120], y2)[:, -1]
    _, f2 = kstep_forecasts(net, p, y2, ux2, DT, [8], warmup=w)
    assert f2[8][0] == pytest.approx(f0[8][0], abs=1e-9)  # origin w: only y up to w used


def test_measured_neighbour_recovers_the_coupling_of_the_full_model():
    # two coupled rooms simulated; zone 0 alone with zone 1's measured temperature as the
    # "nbr" input must recover R_z0_z1 (as Rn_z0) and zone 0's own parameters
    u = make_inputs(21, 2, DT, 5)
    _, y = simulate(TWO, TRUE, u, DT, seed=6)
    one = parse_network(1, ["z0-amb"], ["z0"])
    net = replace(one, augment=("nbr@z0",))
    assert net.inputs[-1] == "Tn" and "Rn_z0" in net.params
    hour = (np.arange(len(u)) * DT) % 24
    ux = np.hstack([u[:, :3], augment_inputs(net, y[:, :1], hour, tn=y[:, 1])])
    init = with_disturbance_defaults(net, dict(C_z0=1.0, R_z0_amb=4.0, Aw_z0=1.0,
                                               sigma_z0=0.1, e_z0=0.05))  # fmt: skip
    r = fit_ml(net, y[:, :1], ux, init, dt=DT, bounds="wide")
    for k in ("Rn_z0", "R_z0_amb", "C_z0"):
        ref = TRUE["R_z0_z1"] if k == "Rn_z0" else TRUE[k]
        assert r.params[k] == pytest.approx(ref, rel=0.2), k


def test_mlp_gain_at_its_start_values_leaves_the_loss_unchanged():
    u = make_inputs(6, 2, DT, 3)
    _, y = simulate(TWO, TRUE, u, DT, seed=4)
    base = (nll(TWO, TRUE, y, u, DT), loss_value(TWO, TRUE, y, u, DT, "kstep_w", warmup=48))
    net = replace(TWO, augment=("mlp",))
    assert network_from_dict(json_round(asdict(net))) == net
    p = with_disturbance_defaults(net, TRUE)  # output layer 0, hidden layers random
    assert any(v != 0 for k, v in p.items() if k.startswith("nn_w0"))
    ux = with_columns(net, u, y)
    aug = (nll(net, p, y, ux, DT), loss_value(net, p, y, ux, DT, "kstep_w", warmup=48))
    assert aug == pytest.approx(base, rel=1e-12)


def test_mlph_forecasts_hold_the_room_temperature_of_the_origin():
    y, u = airing_data(6, 7)
    net = replace(TWO, augment=("mlph@z1", "cond@z0"))
    ux = with_columns(net, u, y)
    rng = np.random.default_rng(0)
    p = {k: v + (0.3 * rng.normal() if k.startswith("nn_") else 0.0)
         for k, v in with_disturbance_defaults(net, TRUE).items()}  # fmt: skip
    pt = tensors(p)
    data = apply_inputs(net, pt, to_tensors(make_windows(y, ux), net.n_states))
    assert data["hold_col"] == [net.inputs.index("cond_z0"), net.inputs.index("mlph_z1")]
    with torch.no_grad():
        sysd = discrete_system(net, pt, DT)
        scan, loop = (float(kstep_loss(*sysd, data, 12, 1, 48, scan=s)) for s in (True, False))
    assert scan == pytest.approx(loop, rel=1e-9)
    _, f0 = kstep_forecasts(net, p, y[:120], ux[:120], DT, [8], warmup=48)
    y2 = y[:120].copy()
    y2[49:] += 5.0
    _, f2 = kstep_forecasts(net, p, y2, with_columns(net, u[:120], y2), DT, [8], warmup=48)
    assert f2[8][0] == pytest.approx(f0[8][0], abs=1e-9)


def occupancy(t: np.ndarray) -> np.ndarray:
    """Unknown gain of zone 0 [kW]: 0.5 kW 7-9 h and 17-22 h on 5 of 7 days (not a
    two-harmonic daily profile)."""
    hour, day = t % 24, (t // 24) % 7
    on = ((hour >= 7) & (hour < 9)) | ((hour >= 17) & (hour < 22))
    return 0.5 * (on & (day < 5))


def test_mlp_learns_a_weekly_occupancy_gain_at_least_as_well_as_four():
    u = make_inputs(42, 2, DT, 1)
    t = np.arange(len(u)) * DT
    ut = u.copy()
    ut[:, 2] += occupancy(t)
    _, y = simulate(TWO, TRUE, ut, DT, seed=2)
    tr, te = slice(0, 28 * 48), slice(28 * 48, None)
    err = {}
    for aug in ((), ("four",), ("mlp@z0",)):
        net = replace(TWO, augment=aug)
        ux = with_columns(net, u, y)
        res = fit_ml(net, y[tr], ux[tr], with_disturbance_defaults(net, TRUE), dt=DT,
                     bounds="wide", max_iter=150, loss="kstep_w", chunk=7 * 48, warmup=48,
                     kstep_horizon=24, kstep_stride=4, l2=1e-5)  # fmt: skip
        err[aug] = kstep_rmse(net, res.params, y[te], ux[te], DT, [12], warmup=48)[12]
    assert err[("mlp@z0",)] <= err[("four",)] < err[()], err


def airing_fit(aug: tuple[str, ...], **kw) -> tuple:
    """Fit of TWO + aug on the airing data; (net, params, 1 h test RMSE, data)."""
    y, u = airing_data(21, 5)
    net = replace(TWO, augment=aug)
    ux = with_columns(net, u, y)
    res = fit_ml(net, y[TR], ux[TR], with_disturbance_defaults(net, TRUE), dt=DT,
                 bounds="wide", max_iter=100, loss="kstep_w", chunk=7 * 48, warmup=48,
                 kstep_horizon=24, kstep_stride=4, **kw)  # fmt: skip
    return net, res.params, kstep_rmse(net, res.params, y[TE], ux[TE], DT, [4], warmup=48)[4]


def test_condp_adds_peaks_but_cannot_carry_a_constant_conductance():
    from rcfit.augment import conductance

    _, _, base = airing_fit(())
    net, p, err = airing_fit(("condp@z1",))
    assert "hc0_z1" not in net.params
    assert err < 0.7 * base, (err, base)
    H = conductance(net, p, (np.arange(48) * DT) % 24, "condp")[:, 0]
    assert H.min() < 1e-3 * H.max()  # ~0 outside the peaks (daily mean of Fourier = 0)
    assert H[14:18].mean() > 0.1  # kW/K during the 7-9 h airing (true 0.4)
    # a constant conductance cannot be expressed: daily min <= H_SCALE softplus(CONDP_HC0)
    q = dict(p, pa24_z1=0.0, pb24_z1=0.0, pa12_z1=0.0, pb12_z1=0.0)
    assert conductance(net, q, np.arange(24.0), "condp").max() < 2e-4


def test_frozen_physics_fits_only_elements_and_noise():
    from rcfit.fit import element_free

    _, _, base = airing_fit(())
    net = replace(TWO, augment=("cond@z1",))
    free = element_free(net)
    assert "R_z1_amb" not in free and "C_z0" not in free and "Aw_z1" not in free
    assert "hc0_z1" in free and "sigma_z0" in free and "e_z1" in free
    _, p, err = airing_fit(("cond@z1",), free=free)
    assert all(p[k] == TRUE[k] for k in TRUE if k.split("_")[0] in ("C", "R", "Aw"))
    assert p["hc0_z1"] != -3.0 and err < 0.8 * base, (err, base)


def test_element_penalty_shrinks_the_element_heat_flow():
    from rcfit.fit import element_power

    u = make_inputs(21, 2, DT, 1)
    t = np.arange(len(u)) * DT
    ut = u.copy()
    ut[:, 2] += gain(t)
    _, y = simulate(TWO, TRUE, ut, DT, seed=2)
    net = replace(TWO, augment=("four@z0",))
    ux = with_columns(net, u, y)
    # four is zero-mean per day; element_power is its time mean of q^2
    p0 = tensors({**with_disturbance_defaults(net, TRUE), "fa24_z0": 0.6, "fb12_z0": 0.2})
    q = ux[:96, 4:8] @ np.array([0.6, 0.0, 0.0, 0.2])
    assert abs(q.mean()) < 1e-12
    data = to_tensors(make_windows(y, ux), net.n_states)
    assert float(element_power(net, p0, data)) == pytest.approx(np.mean(q**2), rel=1e-9)
    amp = {}
    for lam in (0.0, 3.0):
        res = fit_ml(net, y[TR], ux[TR], with_disturbance_defaults(net, TRUE), dt=DT,
                     bounds="wide", max_iter=100, l2_elements=lam)  # fmt: skip
        amp[lam] = math.hypot(res.params["fa24_z0"], res.params["fb24_z0"])
    assert amp[0.0] == pytest.approx(0.6, rel=0.15)
    assert amp[3.0] < 0.8 * amp[0.0], amp


def weather(u: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {"Ta": u[:, 0], "Ps": u[:, 1], "wind": 3 + np.cumsum(rng.normal(0, 0.05, len(u)))}


def test_xw_recovers_a_solar_aperture_that_follows_the_time_of_day(monkeypatch):
    """True extra solar gain of zone 0 (afternoon sun on a facade): 1.5 m2 x Ps x (1 + sin);
    the xw gain of Ps x sin(24 h) must be found, the unused room stays ~0."""
    u = make_inputs(21, 2, DT, 3)
    hour = (np.arange(len(u)) * DT) % 24
    monkeypatch.setattr(models, "XW_FEATURES", ("Ps", "Pss24", "Psc24"))
    ut = u.copy()
    ut[:, 2] += 1.5 * u[:, 1] * np.sin(2 * np.pi * hour / 24)
    _, y = simulate(TWO, TRUE, ut, DT, seed=4)
    net = replace(TWO, augment=("xw",))
    ux = np.hstack([u, augment_inputs(net, y, hour, weather=weather(u, 5))])
    res = fit_ml(net, y[TR], ux[TR], with_disturbance_defaults(net, TRUE), dt=DT,
                 bounds="wide", max_iter=100)  # fmt: skip
    p = res.params
    assert p["gx1_z0"] == pytest.approx(1.5, abs=0.5)
    assert abs(p["gx1_z1"]) < 0.5


def test_pg_recovers_an_unknown_extra_share_of_the_heating():
    """The real heating of zone 0 is 1.3 x the measured Ph: gpg_z0 ~ 0.3."""
    u = make_inputs(21, 2, DT, 6)
    ut = u.copy()
    ut[:, 2] *= 1.3
    _, y = simulate(TWO, TRUE, ut, DT, seed=7)
    net = replace(TWO, augment=("pg@z0",))
    res = fit_ml(net, y[TR], u[TR], with_disturbance_defaults(net, TRUE), dt=DT,
                 bounds="wide", max_iter=100)  # fmt: skip
    assert res.params["gpg_z0"] == pytest.approx(0.3, abs=0.12)
