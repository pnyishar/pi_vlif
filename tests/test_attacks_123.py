"""Attacks on the 123-bus feeder: several phases per bus, delta loads and moving taps."""
import networkx as nx
import numpy as np
import pandas as pd
import pytest

from attacks.library import SCENARIOS, AttackError, AttackLibrary
from sim.config import REPO_ROOT, load_config
from sim.estimation.wls import FeederEstimator
from sim.feeders import load_feeder
from sim.measurement.hx import measurement_id
from sim.measurement.placement import place_sensors, sensor_sigma

CFG, ACFG = load_config("data_123bus"), load_config("attacks")
pytestmark = pytest.mark.skipif(not (REPO_ROOT / CFG.require("feeder.master_dss")).is_file(),
                                reason="the OpenDSS files are not in data/raw")
STEPS, START = 640, 3


class Case:
    def __init__(self):
        f = self.f = load_feeder(CFG)
        sensors = place_sensors(f, CFG)
        self.ids = [measurement_id(f, s.measurement) for s in sensors]
        self.est = FeederEstimator(f, sensors, np.ones(len(sensors)), CFG)
        level = 0.45 + 0.15 * np.sin(np.linspace(0, 2 * np.pi, 16, endpoint=False))
        solved = [f.solve(f.nominal_load_p * k, f.nominal_load_q * k, np.zeros(f.n_nodes)) for k in level]
        pick = np.arange(STEPS) // 8 % 16
        self.taps = np.array([s.taps for s in solved])[pick]
        assert len(np.unique(self.taps, axis=0)) > 2
        h = self.est.at(self.taps[0]).h
        self.x = np.stack([h.pack_state(s.vm, s.va).numpy() for s in solved])[pick]
        peak = f.nominal_node_load().real * 0.65
        self.lib = AttackLibrary(f, sensors, h, peak, CFG, ACFG, lambda t: self.est.at(t).h, self.taps)
        z = self.lib.evaluate(self.x, self.taps)
        self.z = z + np.random.default_rng(0).standard_normal(z.shape) * sensor_sigma(sensors, z, CFG) * ~self.lib.virtual

    def make(self, scenario, seed=0):
        return self.lib.make(scenario, START, self.z, self.x, np.random.default_rng(seed))


@pytest.fixture(scope="module")
def case():
    return Case()


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_pmu_virtual_and_source_are_never_touched(case, scenario):
    for seed in range(3):
        ep = case.make(scenario, seed)
        assert not ep.a[:, case.lib.pmu | case.lib.virtual].any() and np.abs(ep.a).max() > 1e-6
        np.testing.assert_array_equal(ep.a, case.make(scenario, seed).a)
        if ep.c is not None:
            assert not any(set(case.f.source_nodes) & set(t.tolist()) for t in ep.targets)


@pytest.mark.parametrize("scenario", SCENARIOS[1:])
def test_only_target_loads_change_and_the_residual_does_not(case, scenario):
    ep = case.make(scenario, 1)
    rows = slice(START, START + ep.length)
    before = case.z[rows] - case.lib.evaluate(case.x[rows], case.taps[rows])
    after = case.z[rows] + ep.a - case.lib.evaluate(case.x[rows] + ep.c, case.taps[rows])
    np.testing.assert_allclose(after, before, atol=1e-9)
    d = ep.info["d_load"]
    for kind, factor in (("p_inj", 1.0), ("q_inj", case.lib.q_per_p)):
        for i, node in enumerate(case.f.nodes):
            name = f"{kind}:{node.id}"
            if name in case.ids:
                col = ep.a[:, case.ids.index(name)]
                np.testing.assert_allclose(col, -(d * factor)[:, i], atol=1e-9)
                assert not col[d[:, i] == 0].any()


def test_all_loaded_phases_of_a_bus_change_by_the_same_share(case):
    lib, f = case.lib, case.f
    level = lib._level([lib.load_nodes[k] for k in range(len(lib.load_nodes))], [0.3, 0.6], np.random.default_rng(0))
    for nodes in lib.nodes_at.values():
        share = level[nodes] / lib.peak[nodes]
        assert len({f.nodes[i].bus for i in nodes}) == 1
        np.testing.assert_allclose(share, share[0])
    assert len(lib.nodes_at) == 85


def test_target_buses_are_neighbours_without_other_loads_between(case):
    lib, f = case.lib, case.f
    assert nx.is_connected(lib.graph)
    at = {f.nodes[i].bus: i for i in lib.load_nodes}
    assert lib.graph.has_edge(at["9"], at["11"])       # only 9r and 14 in between
    assert not lib.graph.has_edge(at["47"], at["50"])  # 49 is in between
    ep = case.make("s4", 2)
    chosen = {f.nodes[i].bus for i in ep.targets[0]}
    assert 3 <= len(chosen) <= 6 and nx.is_connected(lib.graph.subgraph([at[b] for b in chosen]))


def test_fixed_point_equals_a_newton_solution(case):
    """The false loads are met exactly: checked with Ybus alone."""
    lib, f = case.lib, case.f
    d = np.zeros((2, f.n_nodes))
    for bus in ("76", "65"):  # delta loads
        d[:, [i for i in f.load_nodes if f.nodes[i].bus == bus]] = 0.004
    x, t = case.x[:2], case.taps[:2]
    shifted = lib.shifted_state(x, d, t)
    s = [v * np.conj((f.ybus(tuple(t[0])) @ v.T).T) for v in (lib._phasors(x), lib._phasors(shifted))]
    rest = np.setdiff1d(np.arange(f.n_nodes), f.source_nodes)
    np.testing.assert_allclose((s[1] - s[0])[:, rest], -(d * (1 + 1j * lib.q_per_p))[:, rest], atol=1e-9)


def test_labels_name_phases(case):
    ep = case.make("s2", 4)
    y = case.lib.labels([ep], pd.date_range("2018-11-01", periods=STEPS, freq="15min"), case.ids)
    row = y.filter(like="y_bus:").iloc[START]
    assert {c.split(":")[1] for c in row.index[row == 1]} == {case.f.nodes[i].id for i in ep.targets[0]}
    assert y["y_attack"].sum() == ep.length


def test_taps_must_belong_to_the_data(case):
    with pytest.raises(AttackError):
        case.lib.make("s2", 0, case.z[:-1], case.x[:-1], np.random.default_rng(0))
