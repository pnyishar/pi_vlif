"""State estimation on the 123-bus feeder: three phases and regulator taps."""
import numpy as np
import pytest
import torch

from sim.config import REPO_ROOT, load_config
from sim.estimation.wls import FeederEstimator
from sim.feeders import load_feeder
from sim.measurement.hx import all_candidates, solver_values
from sim.measurement.placement import Sensor, place_sensors, sensor_sigma

CFG = load_config("data_123bus")
pytestmark = pytest.mark.skipif(not (REPO_ROOT / CFG.require("feeder.master_dss")).is_file(),
                                reason="the OpenDSS files are not in data/raw")


@pytest.fixture(scope="module")
def case():
    f = load_feeder(CFG)
    sensors = place_sensors(f, CFG)
    meas = [s.measurement for s in sensors]
    pv = np.zeros(f.n_nodes)
    pv[f.node_index("30.1")] = pv[f.node_index("83.2")] = 0.003
    states = [f.solve(f.nominal_load_p * k, f.nominal_load_q * k, pv) for k in (0.2, 0.6, 1.0)]
    assert len({s.taps for s in states}) == 3
    z = np.stack([solver_values(s, meas) for s in states])
    sigma = sensor_sigma(sensors, z, CFG)
    noise = np.random.default_rng(5).standard_normal(z.shape) * sigma
    noise[:, [s.device == "virtual" for s in sensors]] = 0
    return f, FeederEstimator(f, sensors, sigma, CFG), states, z, noise


def test_closed_form_jacobian_equals_autodiff(case):
    f, est, states, _, _ = case
    full = [Sensor(m, "ami") for m in all_candidates(f)]
    full = FeederEstimator(f, full, np.ones(len(full)), CFG)
    for e in (est, full):
        h = e.at(states[1].taps).h
        x = h.pack_state(states[1].vm, states[1].va)
        want = h.jacobian(x).numpy()
        np.testing.assert_allclose(h.jacobian_numpy(x.numpy()), want, atol=1e-12 * np.abs(want).max())


def test_cold_start_recovers_the_true_state(case):
    _, est, states, z, _ = case
    for s, row in zip(states, z):
        e = est.at(s.taps).solve(row)
        assert e.converged and e.J < 1e-3 and e.dof == 82
        vm, va = est.at(s.taps).h.unpack_state(torch.from_numpy(e.x))
        np.testing.assert_allclose(vm.numpy(), s.vm, atol=1e-6)
        np.testing.assert_allclose(va.numpy(), s.va, atol=1e-6)


def test_warm_start_across_tap_changes_equals_cold_start(case):
    _, est, states, z, noise = case
    chain = est.run(z + noise, np.array([s.taps for s in states]))
    for s, row, e in zip(states, z + noise, chain):
        cold = est.at(s.taps).solve(row)
        assert e.converged and e.J == pytest.approx(cold.J, abs=1e-3)
        np.testing.assert_allclose(e.x, cold.x, atol=1e-6)


def test_lnr_only_looks_at_real_meters(case):
    _, est, states, z, noise = case
    w = est.at(states[1].taps)
    bad = z[1] + noise[1]
    k = next(i for i, m in enumerate(est.measurements) if m.type == "v_mag")
    bad[k] += 12 * w.sigma[k]
    e = w.solve(bad)
    assert np.isnan(e.normalized[est.virtual]).all() and np.isfinite(e.normalized[~est.virtual]).any()
    assert e.lnr_alarm and e.lnr_index == k and e.chi2_alarm


def test_wrong_taps_raise_the_alarm(case):
    _, est, states, z, noise = case
    wrong = est.at(states[0].taps).solve(z[2] + noise[2])
    assert wrong.chi2_alarm


def test_taps_are_required(case):
    with pytest.raises(ValueError):
        case[1].at(())
    with pytest.raises(ValueError):
        case[1].run(case[3], np.zeros((2, 7), int))


def test_observability_does_not_depend_on_scaling(case):
    """Near-zero impedances and virtual readings spread the weights over many orders of magnitude."""
    f, est, states, z, noise = case
    kinds = np.array([m.type for m in est.measurements])
    taps = states[1].taps
    other = FeederEstimator(f, [Sensor(m, "ami") for m in est.measurements], np.full(len(kinds), 0.01), CFG).at(taps)
    # Lose every reading that depends on the voltage of one node: nothing determines it any more.
    e = est.at(taps)
    jac = e.h.jacobian_numpy(e.flat_start())
    last = jac.shape[1] - f.n_nodes                      # |V| of all nodes comes last in the state
    depends = jac[:, last:] != 0
    node = next(k for k in np.argsort(depends.sum(axis=0)) if k not in f.source_nodes)
    unknown = ~depends[:, node]
    assert unknown.sum() > e.h.n_states                  # so counting readings would not find it
    one_voltage = np.ones(len(kinds), bool)
    one_voltage[np.flatnonzero(kinds == "v_mag")[0]] = False
    for e in (est.at(taps), other):
        assert not e.observable(unknown)
        assert e.observable(one_voltage)
    row = (z + noise)[1]
    assert est.at(taps).solve(np.where(one_voltage, row, np.nan)).converged
    assert not est.at(taps).solve(np.where(unknown, row, np.nan)).observable
