import numpy as np
import pytest
import torch

from rcfit.batch import discrete_systems, fit_many, make_layout
from rcfit.fit import fit_ml, nll
from rcfit.kalman import kalman_filter, make_windows, to_tensors
from rcfit.models import discrete_system, parse_network
from rcfit.simulate import make_inputs, simulate

TWO_ZONES = parse_network(2, ["z0-amb", "z1-amb", "z0-z1"], ["z0", "z1"])
TRUE_2Z = dict(
    C_z0=2.0, C_z1=1.5, R_z0_amb=8.0, R_z1_amb=10.0, R_z0_z1=2.0, Aw_z0=3.0, Aw_z1=2.0,
    sigma_z0=0.1, sigma_z1=0.1, e_z0=0.05, e_z1=0.05,
)  # fmt: skip
# candidates of different size: fewer edges, a hidden mass, floor heating
CANDIDATES = [
    parse_network(2, ["z0-amb", "z1-amb"], ["z0", "z1"]),
    TWO_ZONES,
    parse_network(2, ["z0-amb", "z1-amb", "z0-z1", "z0-h0", "h0-amb"], ["z0", "z1"]),
    parse_network(2, ["z0-amb", "z1-amb", "z0-z1", "z1-h0"], ["z0", "z1"], heat={"z1": "h0"}),
]


def _params(net):
    rng = np.random.default_rng(len(net.params))
    return {k: TRUE_2Z.get(k, float(rng.uniform(0.5, 5.0))) for k in net.params}


def _pack(nets):
    P = max(len(n.params) for n in nets)
    p = torch.ones(len(nets), P, dtype=torch.float64)
    for c, net in enumerate(nets):
        for i, v in enumerate(_params(net).values()):
            p[c, i] = v
    return p


def test_batched_systems_match_single_systems():
    Ad, Bd, Qd, r = discrete_systems(make_layout(CANDIDATES), _pack(CANDIDATES), 0.25)
    for c, net in enumerate(CANDIDATES):
        p = {k: torch.tensor(v, dtype=torch.float64) for k, v in _params(net).items()}
        ref = discrete_system(net, p, 0.25)
        n = net.n_states
        for got, want in zip((Ad[c, :n, :n], Bd[c, :n], Qd[c, :n, :n], r[c]), ref, strict=True):
            assert torch.allclose(got, want, atol=1e-12)


def test_padding_does_not_change_the_likelihood():
    u = make_inputs(n_days=7, n_zones=2, dt=0.25, seed=1)
    _, y = simulate(TWO_ZONES, TRUE_2Z, u, dt=0.25, seed=2)
    N = max(n.n_states for n in CANDIDATES)
    data = to_tensors(make_windows(y, u, 288, 96), N)
    batched = kalman_filter(*discrete_systems(make_layout(CANDIDATES), _pack(CANDIDATES), 0.25),
                            data)[0]  # fmt: skip
    for c, net in enumerate(CANDIDATES):
        single = nll(net, _params(net), y, u, 0.25, chunk=288, warmup=96)
        assert float(batched[c]) == pytest.approx(single, rel=1e-7)  # steady-state tol


@pytest.mark.parametrize("loss", ["nll", "kstep_w"])
def test_fit_many_is_as_good_as_single_fits(loss):
    u = make_inputs(n_days=21, n_zones=2, dt=0.25, seed=3)
    _, y = simulate(TWO_ZONES, TRUE_2Z, u, dt=0.25, seed=4)
    inits = [{k: 2 * v for k, v in _params(net).items()} for net in CANDIDATES]
    kw = dict(dt=0.25, chunk=672, warmup=192, bounds="wide", loss=loss, kstep_horizon=24,
              kstep_stride=8)  # fmt: skip
    batched = fit_many(CANDIDATES, y, u, inits, **kw)
    if loss == "nll":  # the true structure recovers the true parameters
        for k in ("R_z0_z1", "C_z0", "C_z1", "R_z0_amb"):
            assert batched[1].params[k] == pytest.approx(TRUE_2Z[k], rel=0.2), k
    for net, init, b in zip(CANDIDATES, inits, batched, strict=True):
        single = fit_ml(net, y, u, init, **kw)  # optimisers differ: not worse, may be better
        assert b.loss <= single.loss + 0.01 * abs(single.loss), net.describe()


@pytest.mark.parametrize("precision", ["float32", "mixed"])
def test_reduced_precision_fit_matches_float64(precision):
    u = make_inputs(n_days=21, n_zones=2, dt=0.25, seed=3)
    _, y = simulate(TWO_ZONES, TRUE_2Z, u, dt=0.25, seed=4)
    init = [{k: 2 * v for k, v in TRUE_2Z.items()}]
    kw = dict(dt=0.25, chunk=672, warmup=192, bounds="wide")
    f64 = fit_many([TWO_ZONES], y, u, init, **kw)[0]
    f32 = fit_many([TWO_ZONES], y, u, init, **kw, precision=precision)[0]
    assert f32.nll == pytest.approx(f64.nll, abs=1.0)  # reported nll is evaluated in float64
    for k in ("R_z0_z1", "C_z0", "C_z1", "R_z0_amb"):
        assert f32.params[k] == pytest.approx(f64.params[k], rel=0.02), k
