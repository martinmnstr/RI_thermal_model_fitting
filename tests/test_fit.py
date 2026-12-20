import math

import pytest
import torch

from rcfit.fit import fit_ml, nll
from rcfit.models import MODELS, discretize, parse_network, system
from rcfit.simulate import make_inputs, simulate

TRUE_1R1C = dict(C_z0=10.0, R_z0_amb=5.0, Aw_z0=5.0, sigma_z0=0.1, e_z0=0.05)
TWO_ZONES = parse_network(2, ["z0-amb", "z1-amb", "z0-z1"], ["z0", "z1"])
TRUE_2Z = dict(
    C_z0=2.0, C_z1=1.5, R_z0_amb=8.0, R_z1_amb=10.0, R_z0_z1=2.0, Aw_z0=3.0, Aw_z1=2.0,
    sigma_z0=0.1, sigma_z1=0.1, e_z0=0.05, e_z1=0.05,
)  # fmt: skip


def test_discretize_1r1c_matches_analytic_solution():
    p = {k: torch.tensor(v, dtype=torch.float64) for k, v in TRUE_1R1C.items()}
    Ad, Bd, Qd = discretize(*system(MODELS["1R1C"], p), dt=0.25)
    a = math.exp(-0.25 / (5.0 * 10.0))
    assert float(Ad[0, 0]) == pytest.approx(a)
    assert float(Bd[0, 0]) == pytest.approx(1 - a)  # Ta gain: steady-state 1 K/K
    assert float(Qd[0, 0]) == pytest.approx(0.1**2 * 50.0 / 2 * (1 - a**2))


def _van_loan_full_step(A, sigma, dt):
    """Previous Qd: Van Loan over the whole dt (fine while no tau << dt)."""
    M = torch.cat([torch.cat([-A, torch.diag(sigma**2)], 1), torch.cat([0 * A, A.T], 1)], 0)
    E = torch.matrix_exp(M * dt)
    n = len(A)
    return E[n:, n:].T @ E[:n, n:]


def _qd_of_logp(net, p0, dt):
    keys = list(net.params)

    def f(logp):
        p = {k: torch.exp(logp[i]) for i, k in enumerate(keys)}
        return discretize(*system(net, p), dt)[2]

    return f, torch.tensor([math.log(p0[k]) for k in keys], dtype=torch.float64)


def test_qd_matches_previous_van_loan_for_slow_modes():
    p = {k: torch.tensor(v, dtype=torch.float64) for k, v in TRUE_2Z.items()}
    A, B, sigma = system(TWO_ZONES, p)
    Qd = discretize(A, B, sigma, 0.25)[2]
    assert torch.allclose(Qd, _van_loan_full_step(A, sigma, 0.25), rtol=1e-10, atol=0)


def test_qd_and_its_gradient_are_right_for_a_fast_mode():
    fast = dict(TRUE_2Z, C_z1=1e-3)  # tau_min ~ 0.002 h << dt = 0.25 h
    f, logp = _qd_of_logp(TWO_ZONES, fast, 0.25)
    A, _, sigma = system(
        TWO_ZONES, {k: torch.tensor(v, dtype=torch.float64) for k, v in fast.items()}
    )
    lam, V = torch.linalg.eig(A)  # reference: Qd = int_0^dt e^{As} Qc e^{A's} ds
    Vi = torch.linalg.inv(V)
    s = lam[:, None] + lam[None, :]
    ref = (V @ (Vi @ torch.diag(sigma**2).to(V.dtype) @ Vi.T * (s * 0.25).expm1() / s) @ V.T).real
    assert torch.allclose(f(logp), ref, rtol=1e-8, atol=0)
    W = torch.randn(2, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    assert torch.autograd.gradcheck(lambda lp: (f(lp) * W).sum(), logp.requires_grad_())


def test_windowed_likelihood_equals_full_likelihood():
    u = make_inputs(n_days=10, n_zones=2, dt=0.25, seed=1)
    _, y = simulate(TWO_ZONES, TRUE_2Z, u, dt=0.25, seed=2)
    full = nll(TWO_ZONES, TRUE_2Z, y, u, 0.25)
    windowed = nll(TWO_ZONES, TRUE_2Z, y, u, 0.25, chunk=96, warmup=96)
    assert windowed == pytest.approx(full, abs=0.5)  # warm-up makes windows ~exact


def test_fit_recovers_known_1r1c_parameters():
    dt = 1.0
    u = make_inputs(n_days=21, dt=dt, seed=1)
    _, y = simulate(MODELS["1R1C"], TRUE_1R1C, u, dt=dt, seed=2)
    init = {k: 2 * v for k, v in TRUE_1R1C.items()}
    res = fit_ml(MODELS["1R1C"], y, u, init, dt=dt)
    assert res.converged
    for k in ("R_z0_amb", "C_z0", "Aw_z0"):
        assert res.params[k] == pytest.approx(TRUE_1R1C[k], rel=0.15), k


def test_fit_recovers_coupling_between_two_zones():
    dt = 0.5
    u = make_inputs(n_days=28, n_zones=2, dt=dt, seed=3)
    _, y = simulate(TWO_ZONES, TRUE_2Z, u, dt=dt, seed=4)
    init = {k: 2 * v for k, v in TRUE_2Z.items()}
    res = fit_ml(TWO_ZONES, y, u, init, dt=dt, chunk=7 * 48, warmup=2 * 48)
    assert res.converged
    for k in ("R_z0_z1", "C_z0", "C_z1"):
        assert res.params[k] == pytest.approx(TRUE_2Z[k], rel=0.2), k


@pytest.mark.parametrize("loss", ["nll", "kstep"])
def test_bounded_fit_recovers_1r1c_with_either_loss(loss):
    dt = 0.25
    u = make_inputs(n_days=21, dt=dt, seed=1)
    _, y = simulate(MODELS["1R1C"], TRUE_1R1C, u, dt=dt, seed=2)
    init = {k: 2 * v for k, v in TRUE_1R1C.items()}
    res = fit_ml(MODELS["1R1C"], y, u, init, dt=dt, chunk=672, warmup=192, bounds="wide",
                 loss=loss, kstep_horizon=24)  # fmt: skip
    for k in ("C_z0", "R_z0_amb", "Aw_z0"):
        assert res.params[k] == pytest.approx(TRUE_1R1C[k], rel=0.15), k
    assert res.at_bound == []
    # kstep only identifies the ratio sigma / e (it sets the Kalman gain), nll both
    ratio = res.params["sigma_z0"] / res.params["e_z0"]
    assert ratio == pytest.approx(TRUE_1R1C["sigma_z0"] / TRUE_1R1C["e_z0"], rel=0.3)


def test_floor_heating_enters_the_hidden_node():
    net = parse_network(1, ["z0-amb", "z0-h0"], ["z0"], heat={"z0": "h0"})
    p = {k: torch.tensor(1.0, dtype=torch.float64) for k in net.params}
    _, B, _ = system(net, p)
    assert float(B[0, 2]) == 0.0 and float(B[1, 2]) == 1.0  # heat column: only the floor
    true = dict(C_z0=2.0, C_h0=8.0, R_z0_amb=5.0, R_z0_h0=0.5, Aw_z0=3.0,
                sigma_z0=0.05, sigma_h0=0.02, e_z0=0.05)  # fmt: skip
    u = make_inputs(n_days=28, dt=0.25, seed=3)
    _, y = simulate(net, true, u, dt=0.25, seed=4)
    res = fit_ml(net, y, u, {k: 2 * v for k, v in true.items()}, dt=0.25, chunk=672, warmup=192,
                 bounds="wide")  # fmt: skip
    for k in ("C_z0", "C_h0", "R_z0_amb", "R_z0_h0"):
        assert res.params[k] == pytest.approx(true[k], rel=0.15), k


def test_signature_init_finds_steady_state_ua():
    from rcfit.init import signature_init

    u = make_inputs(n_days=28, dt=0.25, seed=1)
    _, y = simulate(MODELS["1R1C"], TRUE_1R1C, u, dt=0.25, seed=2)
    init, sig = signature_init(MODELS["1R1C"], y, u, 0.25)
    assert 1 / sig[0]["UA"] == pytest.approx(TRUE_1R1C["R_z0_amb"], rel=0.15)
    assert init["R_z0_amb"] == pytest.approx(1 / sig[0]["UA"])


@pytest.mark.parametrize("loss", ["nll", "kstep_w"])
def test_vectorised_filter_matches_step_by_step_loop(loss):
    from rcfit.fit import kstep_loss
    from rcfit.kalman import kalman_filter, make_windows, to_tensors
    from rcfit.models import discrete_system

    u = make_inputs(n_days=10, n_zones=2, dt=0.25, seed=1)
    _, y = simulate(TWO_ZONES, TRUE_2Z, u, dt=0.25, seed=2)
    y[200:210, 1] = float("nan")  # a gap: time-varying gain until it has passed
    data = to_tensors(make_windows(y, u, chunk=288, warmup=96), TWO_ZONES.n_states)

    def value_and_grad(scan):
        p = {k: torch.tensor(1.3 * v, dtype=torch.float64, requires_grad=True)
             for k, v in TRUE_2Z.items()}  # fmt: skip
        sysd = discrete_system(TWO_ZONES, p, 0.25)
        if loss == "nll":
            f = kalman_filter(*sysd, data, scan=scan)[0]
        else:
            f = kstep_loss(*sysd, data, 24, 8, 96, "inv_h", scan=scan)
        f.backward()
        return f.item(), torch.stack([p[k].grad for k in TWO_ZONES.params])

    f_loop, g_loop = value_and_grad(False)
    f_scan, g_scan = value_and_grad(True)
    # equal up to the loop's steady-state tolerance (it freezes P once it changes < 1e-10)
    assert f_scan == pytest.approx(f_loop, rel=1e-8)
    assert torch.allclose(g_scan, g_loop, rtol=1e-6, atol=1e-9)
