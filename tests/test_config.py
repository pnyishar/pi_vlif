import pytest

from sim.config import Config, ConfigError, load_config


@pytest.mark.parametrize("name", ["data_33bus", "data_123bus", "attacks"])
def test_project_configs_load(name):
    assert load_config(name).to_dict()


def test_feeder_configs_share_seed_and_have_own_values():
    a, b = load_config("data_33bus"), load_config("data_123bus")
    assert a.require("seed") == b.require("seed")
    assert a.require("hx_check.max_abs_error_pu") == 1e-6
    assert b.require("hx_check.max_abs_error_pu") == 1e-5
    assert b.require("feeder.master_dss").endswith("IEEE123Master.dss")


def test_exponent_without_dot_is_float(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("a: 1e-6\nb: -2E+3\nc: 7\nd: 1e-6x\n")
    assert load_config(p).to_dict() == {"a": 1e-6, "b": -2000.0, "c": 7, "d": "1e-6x"}


def test_missing_and_undecided_parameters_raise():
    cfg = Config({"a": {"b": None, "zero": 0}})
    assert cfg.require("a.zero") == 0
    with pytest.raises(ConfigError, match="missing"):
        cfg.require("a.c")
    with pytest.raises(ConfigError, match="not decided"):
        cfg.require("a.b")


def test_duplicate_key_and_missing_file_raise(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("a: 1\na: 2\n")
    with pytest.raises(ConfigError, match="duplicate"):
        load_config(p)
    with pytest.raises(ConfigError, match="not found"):
        load_config("no_such_config")


def test_hash_ignores_order_but_not_values():
    assert Config({"a": 1, "b": 2}).hash() == Config({"b": 2, "a": 1}).hash()
    assert Config({"a": 1}).hash() != Config({"a": 2}).hash()


def test_returned_values_cannot_change_config():
    cfg = Config({"a": [1, 2]})
    cfg.require("a").append(3)
    assert cfg.require("a") == [1, 2]
