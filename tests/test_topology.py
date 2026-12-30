"""The switching event of the 33-bus topology variant: 12-22 closes and 8-9 opens."""
import networkx as nx
import numpy as np
import pandas as pd
import pytest
import torch

from attacks.library import SCENARIOS, AttackLibrary
from sim.assemble.admittance import load_admittances, save_admittances, setting_file
from sim.config import load_config
from sim.feeders import load_feeder
from sim.measurement.hx import MeasurementFunction
from sim.measurement.placement import place_sensors, sensor_sigma
from sim.powerflow.run import simulate

BEFORE, AFTER = (0,), (1,)


@pytest.fixture(scope="module")
def cfg():
    return load_config("data_33bus:topology")


@pytest.fixture(scope="module")
def feeder(cfg):
    return load_feeder(cfg)


@pytest.fixture(scope="module")
def base():
    return load_feeder(load_config("data_33bus"))


def solve(f, scale=0.6, setting=()):
    return f.solve(f.nominal_load_p * scale, f.nominal_load_q * scale, np.zeros(33), setting)


def test_both_topologies_are_radial_and_differ_in_two_branches(feeder):
    a, b = ({x.id for x in feeder.closed_branches(t)} for t in (BEFORE, AFTER))
    assert len(a) == len(b) == 32 and len(a ^ b) == 2
    for t in (BEFORE, AFTER):
        g = nx.Graph([(x.from_node, x.to_node) for x in feeder.closed_branches(t)])
        assert nx.is_tree(g) and len(g) == 33
    assert len(feeder.active_branches) == 33


def test_first_topology_equals_the_base_feeder(feeder, base):
    a, b = solve(feeder, setting=BEFORE), solve(base)
    np.testing.assert_allclose(a.vm, b.vm, atol=1e-12)
    np.testing.assert_allclose(feeder.ybus(BEFORE).toarray(), base.ybus().toarray(), atol=1e-12)
    ids = [x.id for x in feeder.active_branches]
    keep = [ids.index(x.id) for x in base.active_branches]
    np.testing.assert_allclose(feeder.yf(BEFORE).toarray()[keep], base.yf().toarray(), atol=1e-12)
    np.testing.assert_allclose(a.p_from[keep], b.p_from, atol=1e-12)


def test_solving_in_any_order_gives_the_same_result(feeder):
    first = [solve(feeder, setting=t).vm for t in (BEFORE, AFTER)]
    again = [solve(feeder, setting=t).vm for t in (AFTER, BEFORE)][::-1]
    np.testing.assert_allclose(first, again, atol=1e-12)
    assert np.abs(first[0] - first[1]).max() > 1e-3


@pytest.mark.parametrize("setting", [BEFORE, AFTER])
def test_measurement_function_matches_the_power_flow(feeder, setting):
    st = solve(feeder, setting=setting)
    assert st.converged and st.taps == setting
    v = st.vm * np.exp(1j * st.va)
    s = v * np.conj(feeder.ybus(setting) @ v)
    np.testing.assert_allclose(s[1:], -(feeder.nominal_load_p + 1j * feeder.nominal_load_q)[1:] * 0.6, atol=1e-8)
    flow = v[[b.from_node for b in feeder.active_branches]] * np.conj(feeder.yf(setting) @ v)
    np.testing.assert_allclose(flow, st.p_from + 1j * st.q_from, atol=1e-8)
    closed = {b.id for b in feeder.closed_branches(setting)}
    for k, b in enumerate(feeder.active_branches):
        assert (b.id in closed) == (abs(flow[k]) > 0)


def test_unknown_setting_is_rejected(feeder, base):
    with pytest.raises(ValueError):
        solve(feeder, setting=(2,))
    with pytest.raises(ValueError):
        solve(base, setting=(0,))


def test_the_switch_happens_at_the_configured_step(cfg, feeder):
    index = pd.date_range("2018-11-30 23:15", periods=6, freq="15min")
    assert feeder.schedule(index)[:, 0].tolist() == [0, 0, 0, 1, 1, 1]
    cols = [n.id for n in feeder.nodes]
    p = pd.DataFrame(np.tile(feeder.nominal_load_p * 0.5, (6, 1)), index, cols)
    q = pd.DataFrame(np.tile(feeder.nominal_load_q * 0.5, (6, 1)), index, cols)
    one = simulate(cfg, p, q, p * 0.0, workers=1)
    two = simulate(cfg, p, q, p * 0.0, workers=2)
    for a, b in zip(one, two):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    state, z, status = one
    assert status["topology"].tolist() == [0, 0, 0, 1, 1, 1] and status["converged"].all()
    v = state.to_numpy()
    np.testing.assert_allclose(v[:3], v[[0]].repeat(3, 0), atol=1e-12)
    np.testing.assert_allclose(v[3:], v[[3]].repeat(3, 0), atol=1e-12)
    assert np.abs(v[2] - v[3]).max() > 1e-3


def test_admittances_of_both_topologies_are_stored(feeder, tmp_path):
    save_admittances(tmp_path / "Y.npz", feeder, np.array([BEFORE, AFTER]))
    for k, t in enumerate((BEFORE, AFTER)):
        ybus, yf = load_admittances(tmp_path / "Y.npz", k)
        np.testing.assert_array_equal(ybus.toarray(), feeder.ybus(t).toarray())
        np.testing.assert_array_equal(yf.toarray(), feeder.yf(t).toarray())
    assert setting_file(["topology"], "test") == "topology_test.parquet"
    assert setting_file(["tap:reg1a"], "test") == "taps_test.parquet"


def test_sensors_are_the_same_as_in_the_base(cfg, feeder, base):
    def names(f, c):
        out = []
        for s in place_sensors(f, c):
            m = s.measurement
            where = f.nodes[m.index].id if m.type in ("p_inj", "q_inj", "v_mag", "pmu_angle") else f.active_branches[m.index].id
            out.append((m.type, where, s.device))
        return out
    assert names(feeder, cfg) == names(base, load_config("data_33bus"))


@pytest.fixture(scope="module")
def attack_case(cfg, feeder):
    """300 steps before the switch and 300 after it."""
    sensors = place_sensors(feeder, cfg)
    ms = [s.measurement for s in sensors]
    h_at = {t: MeasurementFunction.from_feeder(feeder, ms, True, t) for t in (BEFORE, AFTER)}
    taps = np.repeat([[0], [1]], 300, axis=0)
    x = np.empty((600, 65))
    for t in (BEFORE, AFTER):
        states = [solve(feeder, s, t) for s in np.linspace(0.35, 0.6, 20)]
        x[taps[:, 0] == t[0]] = np.tile([h_at[t].pack_state(s.vm, s.va).numpy() for s in states], (15, 1))
    z = np.vstack([h_at[t](torch.from_numpy(x[taps[:, 0] == t[0]])).numpy() for t in (BEFORE, AFTER)])
    sigma = sensor_sigma(sensors, z, cfg)
    z = z + np.random.default_rng(0).standard_normal(z.shape) * sigma
    lib = AttackLibrary(feeder, sensors, h_at[BEFORE], feeder.nominal_load_p, cfg, load_config("attacks"),
                        h_at.__getitem__, taps)
    return lib, x, z, taps


@pytest.mark.parametrize("scenario", SCENARIOS[1:])
@pytest.mark.parametrize("start", [10, 298, 310])  # before, across and after the switch
def test_attacks_stay_hidden_in_every_topology(attack_case, scenario, start):
    lib, x, z, taps = attack_case
    ep = next(e for e in (lib.make(scenario, start, z, x, np.random.default_rng(i)) for i in range(20)) if e)
    rows = slice(start, start + ep.length)
    clean = z[rows] - lib.evaluate(x[rows], taps[rows])
    attacked = z[rows] + ep.a - lib.evaluate(x[rows] + ep.c, taps[rows])
    np.testing.assert_allclose(attacked, clean, atol=1e-10)


def test_connected_targets_follow_the_topology(attack_case, feeder):
    lib, x, z, _ = attack_case
    graphs = {t: lib._graph_at(t) for t in (BEFORE, AFTER)}
    bus = {n.bus: i for i, n in enumerate(feeder.nodes)}
    pairs = [(bus[a], bus[b]) for a, b in (("8", "9"), ("12", "22"))] if "8" in bus else [(7, 8), (11, 21)]
    assert [graphs[BEFORE].has_edge(*p) for p in pairs] == [True, False]
    assert [graphs[AFTER].has_edge(*p) for p in pairs] == [False, True]
    for start, t in ((10, BEFORE), (310, AFTER)):
        for i in range(15):
            if lib.make("s4", start, z, x, np.random.default_rng(i)):
                assert lib.graph is graphs[t]


def test_fixed_point_attack_equals_newton_attack(attack_case, base):
    """The variant uses another solver for the attacker's power flow; it must not change the attacks."""
    lib, x, _, taps = attack_case
    cfg = load_config("data_33bus")
    sensors = place_sensors(base, cfg)
    h = MeasurementFunction.from_feeder(base, [s.measurement for s in sensors], True)
    newton = AttackLibrary(base, sensors, h, base.nominal_load_p, cfg, load_config("attacks"))
    d = np.zeros((20, 33))
    d[:, [7, 16, 30]] = [0.002, -0.001, 0.004]
    np.testing.assert_allclose(lib.shifted_state(x[:20], d, taps[:20]), newton.shifted_state(x[:20], d), atol=1e-9)
