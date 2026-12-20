"""Augmentation elements as moves of the structure search (rcfit.discover)."""

import json

import numpy as np

from rcfit.discover import SearchConfig, discover, extensions, search_inputs, with_elements
from rcfit.models import network_from_dict, parse_network
from rcfit.simulate import make_inputs, simulate

DT = 1.0
TWO = parse_network(2, ["z0-amb", "z1-amb", "z0-z1"], ["z0", "z1"])
TRUE = dict(
    C_z0=2.0, C_z1=1.5, R_z0_amb=8.0, R_z1_amb=10.0, R_z0_z1=2.0, Aw_z0=3.0, Aw_z1=2.0,
    sigma_z0=0.05, sigma_z1=0.05, e_z0=0.03, e_z1=0.03,
)  # fmt: skip


def test_structural_moves_keep_the_elements():
    net = with_elements(TWO, ("rw@z1", "four@z0"))
    for _, child in extensions(net, max_hidden=1, floor=True):
        assert child.disturb == ("rw@z1",) and child.augment == ("four@z0",)
        assert child.n_nodes <= 3  # hidden nodes are thermal nodes, not disturbance states


def test_search_accepts_an_element_on_the_room_with_an_unknown_daily_gain():
    u = make_inputs(28, 2, DT, seed=1)
    hour = (np.arange(len(u)) * DT) % 24
    ut = u.copy()
    ut[:, 2] += 0.8 * np.sin(2 * np.pi * (hour - 8) / 24)  # unknown gain in z0 only
    _, y = simulate(TWO, TRUE, ut, DT, seed=2)
    tr, va = slice(0, 21 * 24), slice(21 * 24 - 24, None)
    ux, names = search_inputs(2, ("rw", "four"), y, u, hour, ref=tr)
    cfg = SearchConfig(
        dt=DT, criterion="val_loss", start="full", max_steps=1, max_hidden=1, cold_start=False,
        val_warmup=24, aug_moves=("rw", "four"), inputs=names,
        fit_kwargs={"chunk": 7 * 24, "warmup": 24, "max_iter": 40},
    )  # fmt: skip
    res = discover(y[tr], ux[tr], y[va], ux[va], cfg, log=lambda *_: None)
    step = res["steps"][0]
    moves = {c["move"] for c in step["candidates"]}
    assert {"aug four@z0", "aug rw@z1", "wall z0-amb"} <= moves  # elements compete
    assert step["accepted"] in ("aug four@z0", "aug rw@z0"), step["accepted"]
    net = network_from_dict(json.loads(json.dumps(res["network"])))
    assert net.zones_of(step["accepted"].split()[1].split("@")[0]) == (0,)
