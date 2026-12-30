"""h(x) on the 123-bus feeder: phases, regulators and one Ybus per tap configuration."""
import numpy as np
import pytest
import torch

from sim.config import REPO_ROOT, load_config
from sim.feeders import load_feeder
from sim.measurement.check import evaluate, random_snapshots, run_checks
from sim.measurement.hx import MeasurementFunction, all_candidates, measurement_id, solver_values

CFG = load_config("data_123bus")
pytestmark = pytest.mark.skipif(not (REPO_ROOT / CFG.require("feeder.master_dss")).is_file(),
                                reason="the OpenDSS files are not in data/raw")


@pytest.fixture(scope="module")
def report():
    return run_checks(CFG)


@pytest.fixture(scope="module")
def feeder(report):  # after the report: OpenDSS holds one circuit
    return load_feeder(CFG)


@pytest.fixture(scope="module")
def solved(feeder):
    snaps = random_snapshots(feeder, CFG)
    return [feeder.solve(*next(snaps)) for _ in range(4)]


def test_matches_solver_on_all_snapshots(report):
    assert report["n_snapshots"] == 50 and report["n_states"] == 541
    assert report["n_tap_configurations"] > 1
    assert report["pass"], report["max_abs_error"]


def test_taps_must_be_tracked(report):
    assert report["max_abs_error_if_taps_were_ignored"] > 100 * report["limit_pu"]


def test_snapshots_are_reproducible_and_use_load_nodes(feeder):
    a, b = (next(random_snapshots(feeder, CFG)) for _ in range(2))
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    assert np.count_nonzero(a[2]) == CFG.require("hx_check.random_pv_nodes")


def test_pmu_covers_all_three_head_phases(feeder):
    ids = [measurement_id(feeder, m) for m in all_candidates(feeder)]
    assert [i for i in ids if i.startswith("pmu")] == [
        f"{t}:150.{k}" for t in ("pmu_v_mag", "pmu_angle") for k in (1, 2, 3)]
    assert len(set(ids)) == len(ids)


def test_evaluate_keeps_the_order_of_the_states(feeder, solved):
    meas = all_candidates(feeder)
    mixed = [solved[k] for k in (2, 0, 3, 1, 0)]
    z = np.stack([solver_values(s, meas) for s in mixed])
    np.testing.assert_allclose(evaluate(feeder, mixed, meas, True), z, atol=1e-7)


def test_jacobian_matches_finite_differences(feeder, solved):
    h = MeasurementFunction.from_feeder(feeder, all_candidates(feeder), True, solved[0].taps)
    x = h.pack_state(solved[0].vm, solved[0].va)
    jac = h.jacobian(x)
    step = 1e-5
    direction = torch.as_tensor(np.random.default_rng(1).standard_normal((5, h.n_states)))
    numeric = (h(x + step * direction) - h(x - step * direction)) / (2 * step)
    np.testing.assert_allclose((direction @ jac.T).numpy(), numeric.numpy(), atol=1e-6 * float(jac.abs().max()))
