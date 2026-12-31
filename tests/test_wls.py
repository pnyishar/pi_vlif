from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.optimize import least_squares

from sim.config import Config, load_config
from sim.estimation.check import block_starts
from sim.estimation.wls import WLSEstimator
from sim.feeders import load_feeder
from sim.measurement.hx import MeasurementFunction
from sim.measurement.placement import place_sensors, sensor_sigma


@pytest.fixture(scope="module")
def case():
    cfg = load_config("data_33bus")
    feeder = load_feeder(cfg)
    sensors = place_sensors(feeder, cfg)
    h = MeasurementFunction.from_feeder(feeder, [s.measurement for s in sensors], True)
    pv = np.zeros(33)
    pv[[13, 29]] = 0.01
    st = feeder.solve(feeder.nominal_load_p * 0.6, feeder.nominal_load_q * 0.6, pv)
    x = h.pack_state(st.vm, st.va)
    z = h(x).numpy()
    sigma = sensor_sigma(sensors, z[None], cfg)
    noise = np.random.default_rng(3).standard_normal((300, len(z))) * sigma
    return cfg, WLSEstimator(h, sigma, cfg), x.numpy(), z, noise


def test_noise_free_readings_return_the_true_state(case):
    _, est, x, z, _ = case
    e = est.solve(z)
    assert e.converged and e.J < 1e-9 and not e.chi2_alarm and not e.lnr_alarm
    np.testing.assert_allclose(e.x, x, atol=1e-8)


def test_matches_independent_least_squares(case):
    _, est, _, z, noise = case
    zn = z + noise[0]

    def fun(x):
        return (zn - est.h(torch.from_numpy(x)).numpy()) / est.sigma

    ref = least_squares(fun, est.flat_start(), method="lm", xtol=1e-14, ftol=1e-14, gtol=1e-14)
    e = est.solve(zn)
    assert e.J == pytest.approx(2 * ref.cost, rel=1e-6)
    np.testing.assert_allclose(e.x, ref.x, atol=1e-6)


def test_normalized_residuals_follow_the_omega_formula(case):
    _, est, _, z, noise = case
    e = est.solve(z + noise[1])
    H = est.h.jacobian(torch.from_numpy(e.x)).numpy()
    R = np.diag(est.sigma**2)
    G = H.T @ np.linalg.solve(R, H)
    omega = R - H @ np.linalg.solve(G, H.T)
    want = np.abs(e.residual) / np.sqrt(np.diag(omega))
    shown = np.isfinite(e.normalized)
    np.testing.assert_allclose(e.normalized[shown], want[shown], rtol=1e-3)
    assert e.lnr == np.nanmax(e.normalized) == e.normalized[e.lnr_index]


def test_J_has_the_expected_distribution(case):
    _, est, _, z, noise = case
    J = np.array([e.J for e in est.run(z + noise)])
    se = np.sqrt(2 * 25 / len(J))
    assert abs(J.mean() - 25) < 4 * se


def test_gross_voltage_error_is_found_and_located(case):
    _, est, _, z, noise = case
    k = next(i for i, m in enumerate(est.h.measurements) if m.type == "v_mag")
    bad = z + noise[2]
    bad[k] += 12 * est.sigma[k]
    e = est.solve(bad)
    assert e.chi2_alarm and e.lnr_alarm and e.lnr_index == k


def test_warm_start_changes_speed_not_result(case):
    _, est, x, z, noise = case
    cold, warm = est.solve(z + noise[4]), est.solve(z + noise[4], x)
    np.testing.assert_allclose(cold.x, warm.x, atol=1e-8)
    assert warm.iterations <= cold.iterations


def test_missing_readings_reduce_the_degrees_of_freedom(case):
    _, est, _, z, noise = case
    zm = z + noise[5]
    k = [i for i, m in enumerate(est.h.measurements) if m.type == "v_mag"][:3]
    zm[k] = np.nan
    e = est.solve(zm)
    assert e.converged and e.dof == 22
    assert np.isnan(e.residual[k]).all() and np.isfinite(e.J)
    zm[:] = np.nan
    e = est.solve(zm)
    assert not e.observable and not e.converged and np.isnan(e.J) and not e.chi2_alarm and not e.lnr_alarm


def test_observability_with_lost_readings(case):
    _, est, _, z, noise = case
    kind = np.array([m.type for m in est.h.measurements])
    zm = z + noise[7]
    zm[kind == "q_inj"] = np.nan          # 58 readings cannot determine 65 states
    assert not est.solve(zm).observable
    zm = z + noise[7]
    bus = next(m.index for m in est.h.measurements if m.type == "v_mag")
    zm[[k for k, m in enumerate(est.h.measurements) if m.type == "q_inj" and m.index == bus]] = np.nan
    e = est.solve(zm)                     # one lost Q next to a voltage meter and the flow sensors
    assert e.observable and e.dof == 24


def test_a_gap_does_not_break_the_chain(case):
    _, est, _, z, noise = case
    zs = z + noise[:4]
    zs[1] = np.nan
    out = est.run(zs)
    assert [e.observable for e in out] == [True, False, True, True]
    assert all(out[k].converged for k in (0, 2, 3))
    assert out[2].J == pytest.approx(est.solve(zs[2]).J, rel=1e-6)


def test_a_wrong_solution_is_not_handed_on(case, monkeypatch):
    """Readings missing: an alarm after a warm start is checked from the usual start."""
    _, est, _, z, noise = case
    zs = z + noise[:3]
    zs[:, next(k for k, m in enumerate(est.h.measurements) if m.type == "v_mag")] = np.nan
    right, solve, warm = [est.solve(row) for row in zs], est.solve, []

    def stuck(row, x0=None):
        """Every warm start ends at a wrong solution."""
        e = solve(row)
        if x0 is None:
            return e
        warm.append(1)
        return replace(e, x=e.x + 0.5, J=1e4, chi2_alarm=True)

    monkeypatch.setattr(est, "solve", stuck)
    assert [e.J for e in est.run(zs)] == [e.J for e in right] and len(warm) == 2
    # With all readings there is no second attempt: the base results must not change.
    assert [e.J for e in est.run(z + noise[:3])][1:] == [1e4, 1e4]


def test_no_convergence_is_flagged(case):
    cfg, est, _, z, noise = case
    data = cfg.to_dict()
    data["estimation"]["max_iterations"] = 1
    e = WLSEstimator(est.h, est.sigma, Config(data)).solve(z + noise[6])
    assert not e.converged and np.isnan(e.J) and e.chi2_alarm


def test_check_blocks_do_not_overlap():
    s = block_starts(35040, 20, 100, np.random.default_rng(0))
    assert (np.diff(s) >= 100).all() and s.min() >= 0 and s.max() + 100 <= 35040


def test_observability_agrees_with_the_rank(case):
    """On this small feeder the plain rank of H is reliable, so both must agree."""
    _, est, _, z, _ = case
    jac = est.h.jacobian_numpy(est.flat_start()) / est.sigma[:, None]
    rng, seen = np.random.default_rng(5), []
    for share in np.repeat([0.05, 0.1, 0.15], 100):
        used = rng.random(len(z)) >= share
        rank = np.linalg.matrix_rank(jac[used]) if used.sum() > 65 else 0
        seen.append(est.observable(used))
        assert seen[-1] == (rank == 65)
    assert 30 < sum(seen) < 270
