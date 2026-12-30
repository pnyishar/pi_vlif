import numpy as np
import pytest
import torch

from sim.config import load_config
from sim.feeders import load_feeder
from sim.measurement.check import random_snapshots, run_checks
from sim.measurement.hx import Measurement, MeasurementFunction, all_candidates


@pytest.fixture(scope="module")
def cfg():
    return load_config("data_33bus")


@pytest.fixture(scope="module")
def feeder(cfg):
    return load_feeder(cfg)


@pytest.fixture(scope="module", params=[False, True], ids=["ref_vm_fixed", "ref_vm_state"])
def h(request, feeder):
    return MeasurementFunction.from_feeder(feeder, all_candidates(feeder), request.param)


@pytest.fixture(scope="module")
def solved(feeder, cfg):
    snaps = random_snapshots(feeder, cfg)
    return [feeder.solve(*next(snaps)) for _ in range(3)]


def test_two_bus_case_by_hand():
    """z = j0.1, V1 = 1, V2 = 0.95 at -0.1 rad: P12 = V1 V2 sin(0.1)/X, Q12 = (V1^2 - V1 V2 cos(0.1))/X."""
    y = 1 / 0.1j
    types = ("p_flow", "q_flow", "p_inj", "q_inj")
    meas = [Measurement(t, 0) for t in types] + [Measurement("p_inj", 1), Measurement("q_inj", 1)]
    h = MeasurementFunction(np.array([[y, -y], [-y, y]]), np.array([[y, -y]]), [0], 0, 1.0, 0.0, meas, False)
    got = h(h.pack_state([1.0, 0.95], [0.0, -0.1])).numpy()
    p = 0.95 * np.sin(0.1) / 0.1
    q12 = (1 - 0.95 * np.cos(0.1)) / 0.1
    q2 = (0.95**2 - 0.95 * np.cos(0.1)) / 0.1
    np.testing.assert_allclose(got, [p, q12, p, q12, -p, q2], atol=1e-12)


def test_matches_solver_on_all_snapshots(cfg):
    report = run_checks(cfg)
    assert report["n_snapshots"] == 50
    assert report["pass"], report["max_abs_error"]


def test_state_size_and_round_trip(feeder, h, solved):
    assert h.n_states == 2 * (feeder.n_nodes - 1) + h.ref_vm_in_state
    vm, va = h.unpack_state(h.pack_state(solved[0].vm, solved[0].va))
    np.testing.assert_array_equal(vm.numpy(), solved[0].vm)
    np.testing.assert_allclose(va.numpy(), solved[0].va, atol=1e-15)


def test_closed_form_jacobian_equals_autodiff(h, solved):
    x = h.pack_state(solved[1].vm, solved[1].va)
    np.testing.assert_allclose(h.jacobian_numpy(x.numpy()), h.jacobian(x).numpy(), atol=1e-10)


def test_batch_equals_single(h, solved):
    x = torch.stack([h.pack_state(s.vm, s.va) for s in solved])
    np.testing.assert_allclose(h(x).numpy(), torch.stack([h(xi) for xi in x]).numpy(), atol=1e-12)
    np.testing.assert_allclose(
        h.jacobian(x).numpy(), torch.stack([h.jacobian(xi) for xi in x]).numpy(), atol=1e-10)


def test_jacobian_matches_finite_differences(h, solved):
    x = h.pack_state(solved[0].vm, solved[0].va)
    step = 1e-6
    eye = torch.eye(h.n_states, dtype=x.dtype) * step
    numeric = ((h(x + eye) - h(x - eye)) / (2 * step)).T
    np.testing.assert_allclose(h.jacobian(x).numpy(), numeric.numpy(), atol=1e-5)


def test_backward_pass_agrees_with_jacobian(h, solved):
    x = h.pack_state(solved[0].vm, solved[0].va).requires_grad_()
    w = torch.linspace(-1, 1, h.n_measurements, dtype=x.dtype)
    (h(x) * w).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), (w @ h.jacobian(x.detach())).numpy(), atol=1e-9)


def test_selection_keeps_requested_order(feeder, solved):
    meas = [Measurement("q_flow", 4), Measurement("v_mag", 17), Measurement("p_inj", 5),
            Measurement("pmu_angle", 0), Measurement("p_flow", 0)]
    h = MeasurementFunction.from_feeder(feeder, meas, False)
    s = solved[0]
    got = h(h.pack_state(s.vm, s.va)).numpy()
    np.testing.assert_allclose(got, [s.q_from[4], s.vm[17], s.p_inj[5], 0.0, s.p_from[0]], atol=1e-8)


@pytest.mark.parametrize("bad", [Measurement("volts", 0), Measurement("v_mag", 33), Measurement("p_flow", 32)])
def test_invalid_measurements_are_rejected(feeder, bad):
    with pytest.raises(ValueError):
        MeasurementFunction.from_feeder(feeder, [bad], False)
