from collections import Counter

import numpy as np
import pytest

from sim.config import Config, load_config
from sim.feeders import load_feeder
from sim.measurement.build import observability
from sim.measurement.hx import Measurement, MeasurementFunction
from sim.measurement.placement import (Sensor, describe, draw_missing_mask, draw_noise,
                                       place_sensors, sensor_sigma)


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


def test_missing_mask_share(cfg, sensors):
    assert not draw_missing_mask(sensors, 100, cfg, "x").any()
    data = cfg.to_dict()
    data["measurement"]["missing_fraction"] = 0.2
    assert draw_missing_mask(sensors, 5000, Config(data), "x").mean() == pytest.approx(0.2, abs=0.01)


def test_observability_detects_lost_meters(feeder, sensors):
    st = feeder.solve(feeder.nominal_load_p * 0.5, feeder.nominal_load_q * 0.5, np.zeros(33))

    def rank(chosen):
        h = MeasurementFunction.from_feeder(feeder, [s.measurement for s in chosen], True)
        return observability(h, h.pack_state(st.vm, st.va), np.ones(len(chosen)))["rank"]

    assert rank(sensors) == 65
    assert rank([s for s in sensors if s.measurement.type != "p_inj"]) < 65
