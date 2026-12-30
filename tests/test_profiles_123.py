"""Profile assignment on the 123-bus feeder: several loads and phases per bus."""
import numpy as np
import pandas as pd
import pytest

from sim.config import REPO_ROOT, load_config
from sim.feeders import load_feeder
from sim.profiles.process import assign, build_bus_series, year_index

CFG = load_config("data_123bus")
pytestmark = pytest.mark.skipif(not (REPO_ROOT / CFG.require("feeder.master_dss")).is_file(),
                                reason="the OpenDSS files are not in data/raw")
RES, COM = [f"res_{i}" for i in range(12)], [f"com_{i}" for i in range(9)]
PV = ["pv_a", "pv_b", "pv_c"]


@pytest.fixture(scope="module")
def f():
    return load_feeder(CFG)


@pytest.fixture(scope="module")
def built(f):
    rng = np.random.default_rng(0)
    idx = year_index(2018, 15)[:200]
    kw = pd.DataFrame(rng.uniform(1, 5, (200, 21)), idx, RES + COM)
    pv = pd.DataFrame(rng.uniform(0, 0.9, (200, 3)), idx, PV)
    mapping = assign(f, CFG, RES, COM, PV)
    return mapping, build_bus_series(f, CFG, kw, kw * 0.3, pv, mapping), pv


def test_classes_follow_the_total_load_of_the_bus(built):
    loads = built[0]["loads"]
    com = {b for b, m in loads.items() if m["class"] == "commercial"}
    assert len(loads) == 85 and com == {"47", "48", "49", "64", "65", "66", "76"}


def test_every_load_peaks_at_its_nominal_value(f, built):
    p, q, _, _ = built[1]
    assert list(p.columns) == f.load_ids
    np.testing.assert_allclose(p.max(), f.nominal_load_p)
    np.testing.assert_allclose(q.max(), f.nominal_load_q)


def test_loads_at_one_bus_share_the_shape(f, built):
    p = built[1][0]
    at_76 = [i for i, b in zip(f.load_ids, f.load_buses) if b == "76"]
    assert len(at_76) == 3
    shapes = p[at_76] / p[at_76].max()
    np.testing.assert_allclose(shapes.iloc[:, 0], shapes.iloc[:, 2])


def test_pv_is_equal_per_bus_and_split_over_the_phases(built):
    mapping, (_, _, g, installed), pv = built
    assert {c.split(".")[0] for c in g.columns[g.max() > 0]} == {str(b) for b in CFG.require("profiles.pv_buses")}
    assert (g.max() > 0).sum() == 6 * 3 + 4
    unit = installed / 10
    np.testing.assert_allclose(g["16.3"], pv[mapping["pv"]["16"]] * unit)
    np.testing.assert_allclose(g["30.2"], pv[mapping["pv"]["30"]] * unit / 3)
