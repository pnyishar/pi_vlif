import numpy as np
import pandas as pd
import pytest

from sim.config import load_config
from sim.feeders import load_feeder
from sim.profiles.download import fetch
from sim.profiles.process import (assign, build_bus_series, fill_short_gaps, parse_time,
                                  scale_to_peak, year_index)

RES = [f"res_{i}" for i in range(12)]
COM = [f"com_{i}" for i in range(9)]
PV = ["pv_a", "pv_b", "pv_c"]


@pytest.fixture(scope="module")
def cfg():
    return load_config("data_33bus")


@pytest.fixture(scope="module")
def feeder(cfg):
    return load_feeder(cfg)


@pytest.fixture(scope="module")
def built(cfg, feeder):
    rng = np.random.default_rng(0)
    idx = year_index(2018, 15)[:200]
    kw = pd.DataFrame(rng.uniform(1, 5, (200, 21)), idx, RES + COM)
    pv = pd.DataFrame(rng.uniform(0, 0.9, (200, 3)), idx, PV)
    mapping = assign(feeder, cfg, RES, COM, PV)
    return mapping, build_bus_series(feeder, cfg, kw, kw * 0.3, pv, mapping), pv


def test_year_length():
    assert len(year_index(2018, 15)) == 35040
    assert len(year_index(2016, 15)) == 35136


def test_both_time_formats_parse_alike():
    text = pd.Series(["2018-01-01 00:15:00:00", "2019-01-01 00:00:00:00"])
    want = pd.DatetimeIndex(["2018-01-01 00:15", "2019-01-01 00:00"])
    assert list(parse_time(text)) == list(want) == list(parse_time(pd.Series(want)))


def test_only_short_inner_gaps_are_filled():
    s = np.arange(30.0)
    s[[0, 5, 6, 7, 8, 15, 16, 17, 18, 19]] = np.nan  # edge, 4 steps, 5 steps
    df = pd.DataFrame({"a": s}, index=pd.date_range("2018", periods=30, freq="15min"))
    out, info = fill_short_gaps(df, 4)
    np.testing.assert_allclose(out["a"][5:9], [5, 6, 7, 8])
    assert out["a"].isna().sum() == 6 and info["interpolated_values"] == 4
    assert [g["steps"] for g in info["long_gaps"]] == [1, 5]


def test_assignment_rules(cfg, feeder, built):
    loads = built[0]["loads"]
    assert len(loads) == 32 and "1" not in loads
    com = {b: m["profiles"][0] for b, m in loads.items() if m["class"] == "commercial"}
    assert set(com) == {"7", "8", "24", "25", "30", "31", "32"}
    assert len(set(com.values())) == len(com)
    homes = [m["profiles"] for m in loads.values() if m["class"] == "residential"]
    assert all(len(set(h)) == cfg.require("profiles.homes_per_residential_bus") for h in homes)
    assert assign(feeder, cfg, RES[::-1], COM[::-1], PV) == built[0]


def test_bus_peaks_and_installed_pv(cfg, feeder, built):
    mapping, (p, q, g, installed), pv = built
    np.testing.assert_allclose(p.max(), feeder.nominal_load_p)
    np.testing.assert_allclose(q.max(), feeder.nominal_load_q)
    assert installed == pytest.approx(cfg.require("profiles.pv_penetration") * p.sum(axis=1).max())
    np.testing.assert_allclose(g["14"], pv[mapping["pv"]["14"]] * installed / 6)
    assert set(g.columns[g.max() > 0]) == {"14", "18", "22", "25", "30", "33"}


def test_flat_zero_profile_is_rejected():
    with pytest.raises(ValueError):
        scale_to_peak(np.zeros(5), 1.0)


def test_incomplete_download_is_rejected(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"12345")
    target = tmp_path / "out.bin"
    with pytest.raises(OSError):
        fetch(src.as_uri(), target, 6, 5)
    assert not target.exists()
    assert fetch(src.as_uri(), target, 5, 5) and not fetch(src.as_uri(), target, 5, 5)
