import pytest

from rcfit.fit import fit_ml
from rcfit.models import MODELS, drift_equations
from rcfit.rbridge import ctsm_available, fit_ctsm
from rcfit.simulate import make_inputs, simulate


def test_drift_equations_for_tite():
    assert drift_equations(MODELS["2R2C"]) == [
        "dTz0 ~ ((Th0 - Tz0)/R_z0_h0 + Aw_z0*Ps + Phz0)/C_z0*dt + sigma_z0*dwz0",
        "dTh0 ~ ((Tz0 - Th0)/R_z0_h0 + (Ta - Th0)/R_h0_amb)/C_h0*dt + sigma_h0*dwh0",
    ]


@pytest.mark.skipif(not ctsm_available(), reason="needs R + ctsmTMB (server)")
def test_torch_and_ctsm_agree_on_1r1c(tmp_path):
    true = dict(C_z0=10.0, R_z0_amb=5.0, Aw_z0=5.0, sigma_z0=0.1, e_z0=0.05)
    u = make_inputs(n_days=14, dt=1.0, seed=1)
    _, y = simulate(MODELS["1R1C"], true, u, dt=1.0, seed=2)
    init = {k: 2 * v for k, v in true.items()}
    ours = fit_ml(MODELS["1R1C"], y, u, init, dt=1.0)
    ref = fit_ctsm(MODELS["1R1C"], y, u, init, 1.0, tmp_path)
    assert ours.nll == pytest.approx(ref["nll"], abs=0.1)
    for k in ("C_z0", "R_z0_amb", "Aw_z0"):
        assert ours.params[k] == pytest.approx(ref["params"][k], rel=0.02), k
