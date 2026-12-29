import networkx as nx
import numpy as np
import pandas as pd
import pytest
import torch

from attacks.library import SCENARIOS, AttackError, AttackLibrary, Episode
from sim.config import load_config
from sim.feeders import load_feeder
from sim.measurement.hx import MeasurementFunction, measurement_id
from sim.measurement.placement import place_sensors, sensor_sigma

STEPS = 700


@pytest.fixture(scope="module")
def case():
    cfg, acfg = load_config("data_33bus"), load_config("attacks")
    f = load_feeder(cfg)
    sensors = place_sensors(f, cfg)
    h = MeasurementFunction.from_feeder(f, [s.measurement for s in sensors], True)
    states = []
    for scale in np.linspace(0.35, 0.6, 20):
        st = f.solve(f.nominal_load_p * scale, f.nominal_load_q * scale, np.zeros(33))
        states.append(h.pack_state(st.vm, st.va).numpy())
    x = np.tile(np.array(states), (STEPS // 20, 1))
    z0 = h(torch.from_numpy(x)).numpy()
    sigma = sensor_sigma(sensors, z0, cfg)
    z = z0 + np.random.default_rng(0).standard_normal(z0.shape) * sigma
    lib = AttackLibrary(f, sensors, h, f.nominal_load_p, cfg, acfg)
    ids = [measurement_id(f, s.measurement) for s in sensors]
    return lib, acfg, f, h, x, z, ids


def episodes(case, scenario, n=4):
    lib, _, _, _, x, z, _ = case
    out = [lib.make(scenario, 3, z, x, np.random.default_rng(100 + i)) for i in range(n)]
    assert all(out)
    return out


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_never_touches_pmu_or_reference_and_is_reproducible(case, scenario):
    lib, _, f, _, x, z, ids = case
    ep = episodes(case, scenario, 1)[0]
    assert not ep.a[:, [i for i, s in enumerate(ids) if s.startswith("pmu")]].any()
    if scenario != "s1":
        assert not any(f.slack in t for t in ep.targets)
    again = lib.make(scenario, 3, z, x, np.random.default_rng(100))
    np.testing.assert_array_equal(ep.a, again.a)


def test_s1_scales_one_to_three_meters(case):
    _, acfg, _, _, _, z, _ = case
    low, high = acfg.require("s1_random.epsilon_abs")
    for ep in episodes(case, "s1", 10):
        hit = np.flatnonzero(ep.a.any(axis=0))
        assert 1 <= len(hit) <= 3 and 4 <= ep.length <= 16
        ratio = ep.a[:, hit] / z[3 : 3 + ep.length, hit]
        np.testing.assert_allclose(ratio, np.tile(ratio[0], (ep.length, 1)))
        assert (np.abs(ratio) >= low - 1e-12).all() and (np.abs(ratio) <= high + 1e-12).all()


@pytest.mark.parametrize("scenario", SCENARIOS[1:])
def test_stealthy_attack_only_falsifies_target_loads(case, scenario):
    """The residual at x_hat + c is unchanged, and only target buses report another injection."""
    _, _, f, h, x, z, ids = case
    for ep in episodes(case, scenario, 2):
        rows = slice(3, 3 + ep.length)
        clean = z[rows] - h(torch.from_numpy(x[rows])).numpy()
        attacked = z[rows] + ep.a - h(torch.from_numpy(x[rows] + ep.c)).numpy()
        np.testing.assert_allclose(attacked, clean, atol=1e-12)
        d = ep.info["d_load"]
        for i in range(1, 33):
            col = ids.index(f"p_inj:{i + 1}")
            np.testing.assert_allclose(ep.a[:, col], -d[:, i], atol=1e-11)


@pytest.mark.parametrize("scenario", SCENARIOS[1:])
def test_plausibility_rules(case, scenario):
    lib, acfg, _, h, x, _, _ = case
    low, high = acfg.require("common.plausible_v_range_pu")
    for ep in episodes(case, scenario):
        xh = x[3 : 3 + ep.length]
        vm = h.unpack_state(torch.from_numpy(xh + ep.c))[0].numpy()
        assert vm.min() >= low and vm.max() <= high
        load = -lib._pf(torch.from_numpy(xh + ep.c)).numpy()[:, :32][:, lib.no_pv[1:]]
        assert load.min() > -1e-9


def test_s2_and_s4_shape(case):
    lib, _, f, *_ = case
    for ep in episodes(case, "s2"):
        assert 4 <= ep.length <= 16 and 1 <= len(ep.targets[0]) <= 3
        d = np.abs(ep.info["d_load"][0][ep.targets[0]]) / lib.peak[ep.targets[0]]
        assert (d >= 0.3).all() and (d <= 0.6).all()
        assert (ep.info["d_load"] == ep.info["d_load"][0]).all()
    for ep in episodes(case, "s4"):
        assert 8 <= ep.length <= 32 and 3 <= len(ep.targets[0]) <= 6
        assert nx.is_connected(f.graph().subgraph(ep.targets[0]))


def test_s3_ramps_then_holds(case):
    for ep in episodes(case, "s3"):
        ramp = ep.info["ramp_steps"]
        level = np.abs(ep.info["d_load"]).sum(axis=1)
        assert ramp in (48, 96, 192) and ep.length == ramp + 8
        np.testing.assert_allclose(np.diff(level[:ramp]), level[0], rtol=1e-9)
        np.testing.assert_allclose(level[ramp - 1 :], level[-1])


def test_s5_stages_are_ordered_and_nested(case):
    seen = set()
    for ep in episodes(case, "s5", 8):
        seen.add(len(ep.info["stages"]))
        assert (np.diff(ep.stage) >= 0).all() and ep.stage[0] == 1 and ep.stage.max() in (3, 4)
        sets = {s: set(np.concatenate([t for t, k in zip(ep.targets, ep.stage) if k == s]).tolist())
                for s in np.unique(ep.stage)}
        assert len(sets[1]) == 1 and 2 <= len(sets[2]) <= 3 and 3 <= len(sets[3]) <= 6
        assert sets[1] <= sets[2] <= sets[3]
        assert sets.get(4, sets[3]) == sets[3]
        assert 0.1 < np.mean([len(t) > 0 for t, k in zip(ep.targets, ep.stage) if k == 1]) < 0.5
    assert seen == {3, 4}


def test_labels(case):
    lib, _, _, _, x, z, ids = case
    ep = episodes(case, "s5", 1)[0]
    idx = pd.date_range("2018-11-01", periods=STEPS, freq="15min")
    y = lib.labels([ep], idx, ids)
    inside = y["episode_id"] == 0
    assert inside.sum() == ep.length and (y.loc[~inside].drop(columns="episode_id") == 0).all().all()
    on = y["y_attack"] == 1
    np.testing.assert_array_equal(on[inside], np.abs(ep.a).max(axis=1) > 1e-9)
    assert (y.loc[on, "y_scenario"] == 5).all() and (y.loc[on, "y_stage"] > 0).all()
    assert (y.loc[~on].filter(like="y_") == 0).all().all()
    row = int(np.flatnonzero(on)[-1])
    got = np.flatnonzero(y.filter(like="y_bus:").iloc[row])
    np.testing.assert_array_equal(got, ep.targets[row - 3])
    with pytest.raises(AttackError):
        lib.labels([ep, ep], idx, ids)


def test_episode_that_does_not_fit_is_refused(case):
    lib, _, _, _, x, z, _ = case
    for s in SCENARIOS:
        assert lib.make(s, STEPS - 2, z, x, np.random.default_rng(0)) is None


def test_reference_node_cannot_be_targeted(case):
    lib, _, _, _, x, _, _ = case
    d = np.zeros((1, 33))
    d[0, 0] = 0.01
    with pytest.raises(AttackError):
        lib.shifted_state(x[:1], d)
