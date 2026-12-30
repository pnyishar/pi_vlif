from collections import Counter

import numpy as np
import pytest

from sim.config import Config, load_config
from sim.feeders import load_feeder
from sim.measurement.build import observability
from sim.measurement.hx import Measurement, MeasurementFunction
from sim.measurement.placement import (Sensor, describe, draw_missing_mask, draw_noise,
                                       meter_of, place_sensors, sensor_sigma)


@pytest.fixture(scope="module")
def cfg():
    return load_config("data_33bus")


@pytest.fixture(scope="module")
def feeder(cfg):
    return load_feeder(cfg)


@pytest.fixture(scope="module")
def sensors(feeder, cfg):
    return place_sensors(feeder, cfg)


def with_value(cfg, section, key, value):
    data = cfg.to_dict()
    data["measurement"][section][key] = value
    return Config(data)


def test_default_placement(feeder, sensors):
    rows = describe(feeder, sensors, np.ones(len(sensors)))
    assert Counter(r["type"] for r in rows) == {
        "pmu_v_mag": 1, "pmu_angle": 1, "p_flow": 4, "q_flow": 4, "p_inj": 32, "q_inj": 32, "v_mag": 16}
    assert len({r["id"] for r in rows}) == 90
    assert {r["branch"] for r in rows if r["type"] == "p_flow"} == {"1-2", "2-19", "3-23", "6-26"}
    assert all(r["bus"] == "1" for r in rows if r["device"] == "pmu")
    assert not any(s.device == "virtual" for s in sensors)  # every bus but the substation has load


def test_too_few_laterals_rejected(feeder, cfg):
    with pytest.raises(ValueError):
        place_sensors(feeder, with_value(cfg, "placement", "lateral_head_branches", ["2-19"]))


def test_sigma_rules(cfg):
    s = [Sensor(Measurement("p_inj", 3), "ami"), Sensor(Measurement("p_inj", 4), "ami"),
         Sensor(Measurement("pmu_angle", 0), "pmu"), Sensor(Measurement("q_inj", 5), "virtual")]
    z = np.array([[-0.01, 1e-5, 0.0, 0.0], [-0.03, -1e-5, 0.0, 0.0]])
    np.testing.assert_allclose(sensor_sigma(s, z, cfg), [0.02 * 0.02, 1e-5, 1e-3, 1e-6])


def test_noise_is_reproducible_and_virtual_is_exact(cfg):
    s = [Sensor(Measurement("p_inj", 3), "ami"), Sensor(Measurement("p_inj", 4), "virtual")]
    sigma = np.array([0.5, 1e-6])
    a = draw_noise(s, sigma, 20000, cfg, "x")
    np.testing.assert_array_equal(a, draw_noise(s, sigma, 20000, cfg, "x"))
    assert a[:, 0].std() == pytest.approx(0.5, rel=0.03) and not a[:, 1].any()


def lose(share, pattern):
    name = "data_33bus" if not share else f"data_33bus:missing_{round(share * 100)}_{pattern}"
    return load_config(name)


@pytest.mark.parametrize("pattern", ["random", "bursts"])
@pytest.mark.parametrize("share", [0.1, 0.2, 0.3])
def test_missing_mask_share(feeder, sensors, share, pattern):
    mask = draw_missing_mask(feeder, sensors, 35040, lose(share, pattern))
    virtual = np.array([s.device == "virtual" for s in sensors])
    assert mask[:, ~virtual].mean() == pytest.approx(share, abs=0.01)
    assert not mask[:, virtual].any()
    np.testing.assert_array_equal(mask, draw_missing_mask(feeder, sensors, 35040, lose(share, pattern)))


def test_base_case_has_no_missing_readings(feeder, sensors, cfg):
    assert not draw_missing_mask(feeder, sensors, 100, cfg).any()


def test_more_random_loss_keeps_the_earlier_losses(feeder, sensors):
    a, b, c = (draw_missing_mask(feeder, sensors, 2000, lose(s, "random")) for s in (0.1, 0.2, 0.3))
    assert (b[a]).all() and (c[b]).all()


def test_bursts_are_outages_of_whole_devices(feeder, sensors):
    mask = draw_missing_mask(feeder, sensors, 20000, lose(0.2, "bursts"))
    groups = {}
    for k, s in enumerate(sensors):
        if s.device != "virtual":
            groups.setdefault(meter_of(feeder, s), []).append(k)
    assert len(groups) == 1 + 4 + 32                      # PMU, line sensors, smart meters
    for columns in groups.values():
        assert (mask[:, columns] == mask[:, columns[:1]]).all()
        edges = np.flatnonzero(np.diff(np.r_[0, mask[:, columns[0]].astype(int), 0]))
        lengths = (edges[1::2] - edges[::2])[1:-1]        # the first and last may be cut off
        assert lengths.min() >= 4 and lengths.max() <= 32  # 1 to 8 hours


def test_observability_detects_lost_meters(feeder, sensors):
    st = feeder.solve(feeder.nominal_load_p * 0.5, feeder.nominal_load_q * 0.5, np.zeros(33))

    def rank(chosen):
        h = MeasurementFunction.from_feeder(feeder, [s.measurement for s in chosen], True)
        return observability(h, h.pack_state(st.vm, st.va), np.ones(len(chosen)))["rank"]

    assert rank(sensors) == 65
    assert rank([s for s in sensors if s.measurement.type != "p_inj"]) < 65
