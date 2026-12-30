"""Sensors on the 123-bus feeder: phases, PV meters and virtual measurements."""
from collections import Counter

import numpy as np
import pytest

from sim.config import REPO_ROOT, load_config
from sim.feeders import load_feeder
from sim.measurement.build import observability
from sim.measurement.hx import MeasurementFunction, solver_values
from sim.measurement.placement import describe, place_sensors

CFG = load_config("data_123bus")
pytestmark = pytest.mark.skipif(not (REPO_ROOT / CFG.require("feeder.master_dss")).is_file(),
                                reason="the OpenDSS files are not in data/raw")


@pytest.fixture(scope="module")
def f():
    return load_feeder(CFG)


@pytest.fixture(scope="module")
def sensors(f):
    return place_sensors(f, CFG)


@pytest.fixture(scope="module")
def solved(f):
    pv = np.zeros(f.n_nodes)
    for b in CFG.require("profiles.pv_buses"):
        pv[f.nodes_of_bus(b)] = 0.002
    return f.solve(f.nominal_load_p * 0.5, f.nominal_load_q * 0.5, pv)


def test_counts_per_device(f, sensors):
    got = Counter((s.device, s.measurement.type) for s in sensors)
    metered = got["ami", "p_inj"]
    assert got["ami", "q_inj"] == metered == len(f.load_nodes) + 12  # 12 PV phases without load
    assert got["pmu", "pmu_v_mag"] == got["pmu", "pmu_angle"] == 3
    assert got["line_sensor", "p_flow"] == got["line_sensor", "q_flow"] == 5 * 3
    assert got["virtual", "p_inj"] == got["virtual", "q_inj"] == f.n_nodes - 3 - metered
    ids = [r["id"] for r in describe(f, sensors, np.ones(len(sensors)))]
    assert len(set(ids)) == len(ids)


def test_half_of_the_load_buses_have_voltage_meters(f, sensors):
    buses = {f.nodes[s.measurement.index].bus for s in sensors if s.measurement.type == "v_mag"}
    assert len(buses) == 42 and buses <= set(f.load_buses)


def test_virtual_measurements_are_truly_zero(sensors, solved):
    z = solver_values(solved, [s.measurement for s in sensors])
    virtual = np.array([s.device == "virtual" for s in sensors])
    assert np.abs(z[virtual]).max() < 1e-8


def test_all_states_are_observable_and_need_the_virtual_measurements(f, sensors, solved):
    def rank(chosen):
        h = MeasurementFunction.from_feeder(f, [s.measurement for s in chosen], True, solved.taps)
        return observability(h, h.pack_state(solved.vm, solved.va), np.ones(len(chosen)))["rank"]

    assert rank(sensors) == 541
    assert rank([s for s in sensors if s.device != "virtual"]) < 541


def test_unknown_names_are_rejected(f):
    with pytest.raises(KeyError):
        f.nodes_of_bus("610")
    with pytest.raises(KeyError):
        f.branch_rows("l999")
