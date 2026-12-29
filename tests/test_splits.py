from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from attacks.library import AttackError, Episode
from sim.assemble.build import readings_frame
from sim.assemble.splits import fits, place_episodes, split_rows
from sim.config import Config, load_config
from sim.profiles.process import year_index

LENGTH = {"s1": 10, "s2": 10, "s3": 120, "s4": 20, "s5": 250}


class FakeLibrary:
    """Episodes of fixed length, so only the placement logic is tested."""

    common = {"compromised_threshold": 1e-9}

    def make(self, scenario, start, z, x_hat, rng):
        n = LENGTH[scenario]
        if start + n > len(z):
            return None
        return Episode(scenario, start, np.ones(n), np.ones((n, 2)), None, [np.array([1])] * n)


@pytest.fixture(scope="module")
def cfg():
    return load_config("data_33bus")


def test_splits_are_chronological_with_a_one_day_gap(cfg):
    idx = year_index(2018, 15)
    r = split_rows(idx, cfg)
    assert str(idx[r["train"][0]]) == "2018-01-01 00:00:00" and str(idx[r["train"][-1]]) == "2018-08-31 23:45:00"
    assert str(idx[r["val"][0]]) == "2018-09-02 00:00:00" and str(idx[r["val"][-1]]) == "2018-10-31 23:45:00"
    assert str(idx[r["test"][0]]) == "2018-11-02 00:00:00" and str(idx[r["test"][-1]]) == "2018-12-31 23:45:00"
    assert r["val"][0] - r["train"][-1] == r["test"][0] - r["val"][-1] == 97
    assert [len(r[k]) for k in ("train", "val", "test")] == [23328, 5760, 5760]


def test_overlapping_split_months_are_rejected(cfg):
    data = cfg.to_dict()
    data["splits"]["val_months"] = [8, 9]
    with pytest.raises(ValueError):
        split_rows(year_index(2018, 15), Config(data))


def test_fits_respects_the_gap_on_both_sides():
    placed = [SimpleNamespace(start=100, length=10)]
    assert fits(90 - 4, 10, placed, 4) and not fits(87, 10, placed, 4)
    assert fits(114, 10, placed, 4) and not fits(113, 10, placed, 4)


@pytest.mark.parametrize("kind", ["s1", "s2", "s3", "s4", "s5", "mixed"])
def test_placement_rules(cfg, kind):
    z = np.zeros((5760, 2))
    c = cfg.require("splits.test_sets")
    eps = place_episodes(kind, FakeLibrary(), z, z, cfg, np.random.default_rng(1))
    share = sum(e.length for e in eps) / len(z)
    assert 0.15 <= share <= 0.20
    gap = c["min_gap_hours"][kind] * 4
    assert all(b.start - (a.start + a.length) >= gap for a, b in zip(eps, eps[1:]))
    if kind == "mixed":
        got = {s: sum(e.scenario == s for e in eps) for s in LENGTH}
        assert got == c["mixed_episodes"]
    again = place_episodes(kind, FakeLibrary(), z, z, cfg, np.random.default_rng(1))
    assert [e.start for e in eps] == [e.start for e in again]


def test_set_in_range_is_accepted_when_nothing_more_fits(cfg):
    """Four 250-step campaigns give 17.4%: below the 17.5% target, and a fifth would exceed 20%."""
    lib, z = FakeLibrary(), np.zeros((5760, 2))
    calls, make = [], lib.make
    lib.make = lambda *args: calls.append(1) or make(*args)
    eps = place_episodes("s5", lib, z, z, cfg, np.random.default_rng(1))
    assert len(eps) == 4 and len(calls) < 100


def test_impossible_placement_raises(cfg):
    data = cfg.to_dict()
    data["splits"]["test_sets"] |= {"min_gap_hours": {"s1": 240}, "max_restarts": 2, "max_placement_tries": 200}
    z = np.zeros((5760, 2))
    with pytest.raises(AttackError):
        place_episodes("s1", FakeLibrary(), z, z, Config(data), np.random.default_rng(0))


def test_reading_files_mask_missing_values():
    idx = pd.date_range("2018", periods=2, freq="15min")
    f = readings_frame(idx, np.ones((2, 2)), np.array([[True, False], [False, False]]), ["a", "b"])
    assert list(f.columns) == ["timestamp", "a", "b", "missing:a", "missing:b"]
    np.testing.assert_array_equal(f["a"].isna(), [True, False])
