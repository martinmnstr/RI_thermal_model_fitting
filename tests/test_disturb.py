"""Disturbance states (unknown inputs) in the Kalman filter, see rcfit.models."""

import math
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from rcfit.evaluate import kstep_rmse
from rcfit.fit import fit_ml, loss_value, nll
from rcfit.init import with_disturbance_defaults
from rcfit.models import network_from_dict, parse_network, system
from rcfit.simulate import make_inputs, simulate

DT = 0.5
TWO = parse_network(2, ["z0-amb", "z1-amb", "z0-z1"], ["z0", "z1"])
TRUE = dict(
    C_z0=2.0, C_z1=1.5, R_z0_amb=8.0, R_z1_amb=10.0, R_z0_z1=2.0, Aw_z0=3.0, Aw_z1=2.0,
    sigma_z0=0.05, sigma_z1=0.05, e_z0=0.03, e_z1=0.03,
)  # fmt: skip


def test_without_disturbances_loss_is_unchanged():
    """Values computed with the code before disturbance states existed (commit 8657bab)."""
    net = parse_network(2, ["z0-amb", "z1-amb", "z0-z1", "z0-h0", "h0-amb"], ["z0", "h0"])
    p = dict(C_z0=2.0, C_z1=1.5, C_h0=10.0, R_z0_amb=8.0, R_z1_amb=10.0, R_z0_z1=2.0,
             R_z0_h0=1.0, R_h0_amb=6.0, Aw_z0=3.0, Aw_h0=2.0, sigma_z0=0.1, sigma_z1=0.1,
             sigma_h0=0.02, e_z0=0.05, e_z1=0.05)  # fmt: skip
    u = make_inputs(4, 2, 0.25, 5)
    _, y = simulate(net, p, u, 0.25, seed=6)
    assert nll(net, p, y, u, 0.25) == pytest.approx(-888.5753769534688, rel=1e-12)
    kw = loss_value(net, p, y, u, 0.25, "kstep_w", warmup=96)
    assert kw == pytest.approx(0.011464180115879082, rel=1e-12)
    assert network_from_dict(asdict(net)) == net
    d = asdict(net)
    del d["disturb"]  # tree JSON written before the field existed
    assert network_from_dict(d) == net


def test_disturbance_states_extend_the_system():
    net = replace(TWO, disturb=("rw", "ou", "osc"))
    assert net.n_states == 2 + 2 + 2 + 4
    assert network_from_dict(asdict(net)) == net
    p0 = {k: torch.tensor(v, dtype=torch.float64) for k, v in TRUE.items()}
    full = with_disturbance_defaults(net, TRUE)
    p = {k: torch.tensor(v, dtype=torch.float64) for k, v in full.items()}
    A0, B0, s0 = system(TWO, p0)
    A, B, s = system(net, p)
    assert torch.equal(A[:2, :2], A0) and torch.equal(B[:2], B0) and torch.equal(s[:2], s0)
    inv_c = torch.diag(1 / torch.tensor([2.0, 1.5]).double())
    assert torch.allclose(A[:2, 2:4], inv_c) and torch.allclose(A[:2, 4:6], inv_c)
    assert torch.all(B[2:] == 0) and torch.all(A[2:, :2] == 0)
    assert torch.all(A[2:4, 2:4] == 0)  # random walk: held in forecasts
    assert torch.allclose(A[4:6, 4:6], -torch.eye(2).double() / 3.0)  # ou decays (tau 3 h)
    eig = torch.linalg.eigvals(A[6:8, 6:8])  # 24 h oscillator
    assert eig.imag.abs().max().item() == pytest.approx(2 * math.pi / 24)


def disturbed_data(n_days: int, seed: int, step: bool) -> tuple[np.ndarray, np.ndarray]:
    """y from TWO with unknown heat inputs: optionally 1 kW for 6 h a day at a random time
    in z0, and a 24 h sine of 0.5 kW amplitude in both rooms; u without them."""
    u = make_inputs(n_days, 2, DT, seed)
    t = np.arange(len(u)) * DT
    dist = np.zeros((len(u), 2))
    rng = np.random.default_rng(seed + 10)
    if step:
        for d in range(n_days):
            s = int((d * 24 + rng.uniform(6, 16)) / DT)
            dist[s : s + int(6 / DT), 0] += 1.0
    dist += 0.5 * np.sin(2 * np.pi * (t - 8) / 24)[:, None]
    ut = u.copy()
    ut[:, 2:] += dist
    _, y = simulate(TWO, TRUE, ut, DT, seed=seed + 1)
    return y, u


def fit_and_score(y, u, disturb: tuple[str, ...], horizon: int) -> float:
    """nll fit on 14 days, h-step RMSE on the following days."""
    net = replace(TWO, disturb=disturb)
    tr, te = slice(0, int(14 * 24 / DT)), slice(int(14 * 24 / DT), None)
    init = with_disturbance_defaults(net, TRUE)
    res = fit_ml(net, y[tr], u[tr], init, dt=DT, bounds="wide", max_iter=100,
                 chunk=7 * 48, warmup=96)  # fmt: skip
    return kstep_rmse(net, res.params, y[te], u[te], DT, [horizon], warmup=96)[horizon]


def test_rw_and_ou_disturbances_improve_short_forecasts():
    y, u = disturbed_data(21, 1, step=True)
    errs = [fit_and_score(y, u, d, 2) for d in [(), ("rw",), ("rw", "osc"), ("ou",)]]
    assert max(errs[1:]) < 0.7 * errs[0], errs


def test_oscillator_improves_day_ahead_forecasts():
    y, u = disturbed_data(21, 1, step=False)
    base, osc = (fit_and_score(y, u, d, 48) for d in [(), ("osc",)])
    assert osc < 0.5 * base, (base, osc)
