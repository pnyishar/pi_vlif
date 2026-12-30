import numpy as np
import pytest

from sim import variants
from sim.config import REPO_ROOT, ConfigError, interim_dir, load_config, processed_dir
from sim.measurement.hx import Measurement
from sim.measurement.placement import Sensor, draw_noise, sensor_sigma


def names():
    return [f"{c}:{n}" for n, v in load_config("variants").to_dict().items() for c in v["configs"]]


@pytest.mark.parametrize("name", names())
def test_a_variant_changes_only_its_own_values_and_folders(name):
    base, cfg = load_config(name.split(":")[0]), load_config(name)
    a, b = base.to_dict(), cfg.to_dict()
    meta = b.pop("variant")
    for key, value in meta["set"].items():
        assert cfg.require(key) == value
        *path, leaf = key.split(".")
        x, y = a, b
        for part in path:
            x, y = x[part], y[part]
        x.pop(leaf, None), y.pop(leaf)
    assert a == b
    for folder in (interim_dir, processed_dir):
        assert folder(cfg) != folder(base) == folder(cfg, base=True)
        assert folder(cfg).parent.name == "variants"


def test_base_folders_are_unchanged():
    cfg = load_config("data_33bus")
    assert interim_dir(cfg) == REPO_ROOT / "data/interim/ieee33"
    assert processed_dir(cfg) == REPO_ROOT / "data/processed/ieee33"


def test_unknown_variant_is_rejected():
    with pytest.raises(ConfigError):
        load_config("data_33bus:no_such")
    with pytest.raises(ConfigError):
        load_config("data_123bus:noise_x3")  # not planned for this feeder


def test_noise_variants_scale_the_same_draws():
    s = [Sensor(Measurement("p_inj", 3), "ami"), Sensor(Measurement("p_inj", 4), "ami"),
         Sensor(Measurement("pmu_angle", 0), "pmu"), Sensor(Measurement("q_inj", 5), "virtual")]
    z = np.array([[0.01, 1e-6, 0.0, 0.0]])
    base, x3 = load_config("data_33bus"), load_config("data_33bus:noise_x3")
    sb, s3 = sensor_sigma(s, z, base), sensor_sigma(s, z, x3)
    np.testing.assert_allclose(s3 / sb, [3, 3, 3, 1])
    np.testing.assert_allclose(draw_noise(s, s3, 50, x3, "f"), 3 * draw_noise(s, sb, 50, base, "f"))


def test_prepare_copies_and_never_links(tmp_path, monkeypatch):
    monkeypatch.setattr("sim.config.REPO_ROOT", tmp_path)
    cfg = load_config("data_33bus:noise_x2")
    source = tmp_path / "data/interim/ieee33"
    for files in variants.RESULTS.values():
        for f in files:
            (source / f).parent.mkdir(parents=True, exist_ok=True)
            (source / f).write_text("base")
    variants.prepare(cfg)
    copy = interim_dir(cfg) / "truth/state.parquet"
    assert not copy.is_symlink()
    copy.write_text("changed")
    assert (source / "truth/state.parquet").read_text() == "base"


def test_without_pv_no_bus_may_appear_to_generate():
    from attacks.library import AttackLibrary
    from sim.feeders import load_feeder
    from sim.measurement.hx import MeasurementFunction
    from sim.measurement.placement import place_sensors

    for name, exempt in (("data_33bus", 6), ("data_33bus:pv_0", 0), ("data_33bus:pv_80", 6)):
        cfg = load_config(name)
        f = load_feeder(cfg)
        sensors = place_sensors(f, cfg)
        h = MeasurementFunction.from_feeder(f, [s.measurement for s in sensors], True)
        lib = AttackLibrary(f, sensors, h, f.nominal_load_p, cfg, load_config("attacks"))
        assert (~lib.no_pv).sum() == exempt
        assert len(sensors) == 90 and len(lib.meters) == 88  # same sensors in every variant
