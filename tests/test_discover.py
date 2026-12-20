import math

import numpy as np
import pytest

from rcfit.discover import (
    SearchConfig,
    child_init,
    discover,
    extensions,
    initial_network,
    lr_pvalue,
    removals,
)
from rcfit.evaluate import kstep_rmse
from rcfit.fit import nll
from rcfit.models import parse_network
from rcfit.simulate import make_inputs, simulate

TWO_ZONES = parse_network(2, ["z0-amb", "z1-amb", "z0-z1"], ["z0", "z1"])
TRUE_2Z = dict(
    C_z0=2.0, C_z1=1.5, R_z0_amb=8.0, R_z1_amb=10.0, R_z0_z1=1.0, Aw_z0=3.0, Aw_z1=2.0,
    sigma_z0=0.1, sigma_z1=0.1, e_z0=0.05, e_z1=0.05,
)  # fmt: skip


def test_extensions_of_two_independent_zones():
    moves = [m for m, _ in extensions(initial_network(2), max_hidden=2)]
    assert sorted(moves) == [
        "edge z0-z1",
        "hidden on z0",
        "hidden on z1",
        "wall z0-amb",
        "wall z1-amb",
    ]


def test_full_start_connects_every_pair_of_zones():
    net = initial_network(3, "full")
    assert {net.edge_name(e) for e in net.edges} == {
        "R_z0_amb", "R_z1_amb", "R_z2_amb", "R_z0_z1", "R_z0_z2", "R_z1_z2"
    }  # fmt: skip
    assert len(removals(net)) == 6


def test_new_wall_mass_starts_close_to_parent():
    u = make_inputs(n_days=7, n_zones=2, dt=0.25, seed=1)
    _, y = simulate(TWO_ZONES, TRUE_2Z, u, dt=0.25, seed=2)
    moves = dict(extensions(TWO_ZONES, max_hidden=1))
    child = moves["wall z0-z1"]
    init = child_init(TWO_ZONES, TRUE_2Z, child, "wall z0-z1")
    parent_nll = nll(TWO_ZONES, TRUE_2Z, y, u, 0.25)
    assert nll(child, init, y, u, 0.25) == pytest.approx(parent_nll, rel=0.05)


def test_lr_pvalue_matches_chi2():
    assert lr_pvalue(100.0, 100.0 - 3.841 / 2, 1) == pytest.approx(0.05, abs=1e-3)


def test_open_loop_error_grows_with_horizon():
    u = make_inputs(n_days=7, n_zones=2, dt=0.25, seed=1)
    _, y = simulate(TWO_ZONES, TRUE_2Z, u, dt=0.25, seed=2)
    rmse = kstep_rmse(TWO_ZONES, TRUE_2Z, y, u, 0.25, [1, 4, 96])
    assert rmse[1] < rmse[4] < rmse[96]
    assert rmse[1] < 0.1


def test_discovery_finds_coupling_between_zones_first():
    dt = 1.0
    u = make_inputs(n_days=21, n_zones=2, dt=dt, seed=5)
    _, y = simulate(TWO_ZONES, TRUE_2Z, u, dt=dt, seed=6)
    cfg = SearchConfig(
        dt=dt,
        max_steps=1,
        max_hidden=0,
        cold_start=False,
        fit_kwargs={"chunk": 72, "warmup": 24, "max_iter": 30},
    )
    res = discover(y, u, None, None, cfg, log=lambda *_: None)
    assert res["steps"][0]["accepted"] == "edge z0-z1"
    assert np.isfinite(res["nll"])


def test_multistep_search_finds_floor_heating():
    truth = parse_network(1, ["z0-amb", "z0-h0"], ["z0"], heat={"z0": "h0"})
    true = dict(C_z0=1.0, C_h0=10.0, R_z0_amb=5.0, R_z0_h0=0.3, Aw_z0=3.0,
                sigma_z0=0.05, sigma_h0=0.02, e_z0=0.05)  # fmt: skip
    u = make_inputs(n_days=28, dt=0.25, seed=5)
    _, y = simulate(truth, true, u, dt=0.25, seed=6)
    tr, va = slice(0, 20 * 96), slice(18 * 96, 28 * 96)  # val starts with 2 d warm-up
    cfg = SearchConfig(
        criterion="val_loss", floor_moves=True, init="signature", cold_start="winner",
        max_steps=1, val_warmup=192, val_horizon=96,
        fit_kwargs={"chunk": 672, "warmup": 192, "bounds": "wide", "loss": "kstep_w",
                    "kstep_stride": 8},
    )  # fmt: skip
    res = discover(y[tr], u[tr], y[va], u[va], cfg, log=lambda *_: None)
    first = res["steps"][0]
    assert first["accepted"] == "floor on z0"
    assert {"val_nll", "val_kstep_w", "val_rmse_96_zones", "time_constants_h"} <= set(
        first["candidates"][0]
    )


def test_fit_logs_loss_trajectory_and_parent_params():
    """Both fit paths log iterations and non-increasing loss at 5/10/20/50/100 iterations;
    each search step keeps the parent's parameters."""
    from rcfit.batch import fit_many
    from rcfit.fit import TRACE_ITERS, fit_ml

    u = make_inputs(n_days=14, n_zones=2, dt=0.25, seed=1)
    _, y = simulate(TWO_ZONES, TRUE_2Z, u, dt=0.25, seed=2)
    init = {k: 1.0 for k in TWO_ZONES.params}
    kw = dict(dt=0.25, chunk=336, warmup=96, max_iter=40, bounds="wide")
    one = fit_ml(TWO_ZONES, y, u, init, **kw)
    many = fit_many([TWO_ZONES], y, u, [init], **kw)[0]
    for res in (one, many):
        assert 0 < res.n_iter <= 40
        trace = [res.loss_at_iter[k] for k in TRACE_ITERS]
        assert all(np.isfinite(trace))
        assert all(a >= b for a, b in zip(trace, trace[1:], strict=False))
        assert trace[-1] == pytest.approx(res.loss, rel=1e-3)  # 40 < 100: final loss

    cfg = SearchConfig(dt=1.0, max_steps=1, max_hidden=0, cold_start=False,
                       fit_kwargs={"chunk": 72, "warmup": 24, "max_iter": 10})  # fmt: skip
    u1 = make_inputs(n_days=14, n_zones=2, dt=1.0, seed=5)
    _, y1 = simulate(TWO_ZONES, TRUE_2Z, u1, dt=1.0, seed=6)
    step = discover(y1, u1, None, None, cfg, log=lambda *_: None)["steps"][0]
    assert set(step["parent_params"]) == set(initial_network(2).params)
    cand = step["candidates"][0]
    assert cand["n_iter"] > 0 and set(cand["loss_at_iter"]) == {
        "5",
        "10",
        "20",
        "50",
        "100",
        "200",
        "300",
    }


def test_physical_prune_drops_dead_edges_but_keeps_nodes_connected():
    from rcfit.discover import physical_prune

    net = parse_network(2, ["z0-amb", "z1-amb", "z0-z1", "z1-h0"], ["z0", "z1"])
    p = {k: 1.0 for k in net.params} | {"R_z0_z1": 5000.0, "R_z1_h0": 9000.0}
    new, params, removed = physical_prune(net, p, 1000.0)
    assert removed == {"R_z0_z1": 5000.0}  # h0's only edge stays
    assert set(params) == set(new.params) and "R_z0_z1" not in params


def test_search_options_physical_prune_excluded_moves_and_checkpoints():
    """Phys prune steps are logged, excluded moves are not offered, the cap grows with
    extra_hidden, and the trial logs validation metrics per iteration checkpoint."""
    dt = 1.0
    u = make_inputs(n_days=14, n_zones=2, dt=dt, seed=5)
    _, y = simulate(TWO_ZONES, TRUE_2Z, u, dt=dt, seed=6)
    tr, va = slice(0, 10 * 24), slice(8 * 24, 14 * 24)
    cfg = SearchConfig(
        dt=dt, criterion="val_loss", start="full", phases=("forward",), max_steps=1,
        cold_start=False, exclude_moves=("hidden",), extra_hidden=1, phys_prune_R=1e-6,
        val_at_iter=True, val_warmup=48, val_horizon=24,
        fit_kwargs={"chunk": 72, "warmup": 24, "max_iter": 8, "loss": "kstep_w",
                    "kstep_horizon": 24, "kstep_stride": 8},
    )  # fmt: skip
    res = discover(y[tr], u[tr], y[va], u[va], cfg, log=lambda *_: None)
    phases = [s["phase"] for s in res["steps"]]
    assert phases[0] == "phys" and phases[-1] == "phys" and "forward" in phases
    assert res["steps"][0]["removed"]  # every R exceeds the tiny threshold
    fwd = next(s for s in res["steps"] if s["phase"] == "forward")
    assert not any(c["move"].startswith("hidden") for c in fwd["candidates"])
    cand = fwd["candidates"][0]
    assert set(cand["val_at_iter"]) == {"5", "10", "20", "50", "100", "200", "300"}
    assert "params" in cand and "start" in res


def test_successive_halving_continues_the_best_share():
    """With screen_iter and top_frac, ceil(top_frac * n) (at least top_k) candidates are
    fitted on; the others are logged as screened out and never selected."""
    dt = 1.0
    u = make_inputs(n_days=14, n_zones=2, dt=dt, seed=5)
    _, y = simulate(TWO_ZONES, TRUE_2Z, u, dt=dt, seed=6)
    cfg = SearchConfig(
        dt=dt, criterion="lr", max_steps=1, max_hidden=1, cold_start=False, screen_iter=3,
        top_k=1, top_frac=0.4, fit_kwargs={"chunk": 72, "warmup": 24, "max_iter": 10},
    )  # fmt: skip
    step = discover(y, u, None, None, cfg, log=lambda *_: None)["steps"][0]
    kept = [c for c in step["candidates"] if not c.get("screened_out")]
    assert len(kept) == math.ceil(0.4 * len(step["candidates"]))
    assert all("screen_seconds" in c for c in kept)
    assert step["accepted"] in {c["move"] for c in kept} | {None}
