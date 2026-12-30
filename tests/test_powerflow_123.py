"""Time series on the 123-bus feeder: regulator taps carry over from step to step."""
import numpy as np
import pandas as pd
import pytest

from sim.config import REPO_ROOT, load_config
from sim.feeders import load_feeder
from sim.powerflow.run import simulate, summarize

CFG = load_config("data_123bus")
pytestmark = pytest.mark.skipif(not (REPO_ROOT / CFG.require("feeder.master_dss")).is_file(),
                                reason="the OpenDSS files are not in data/raw")
STEPS = 24


@pytest.fixture(scope="module")
def inputs():
    f = load_feeder(CFG)
    idx = pd.date_range("2018-01-01", periods=STEPS, freq="15min")
    level = 0.65 - 0.45 * np.cos(np.linspace(0, 4 * np.pi, STEPS))[:, None]  # two load swings
    noise = np.random.default_rng(0).uniform(0.9, 1.1, (STEPS, len(f.load_ids)))
    p = pd.DataFrame(f.nominal_load_p * level * noise, idx, f.load_ids)
    q = pd.DataFrame(f.nominal_load_q * level * noise, idx, f.load_ids)
    g = pd.DataFrame(0.0, idx, [n.id for n in f.nodes])
    g["33.1"], g["95.2"] = 0.009, 0.003
    return p, q, g


@pytest.fixture(scope="module")
def sequential(inputs):
    return simulate(CFG, *inputs, workers=1)


def test_taps_carry_over(inputs, sequential):
    f = load_feeder(CFG)
    taps, history = (0,) * 7, []
    for row in zip(*(x.to_numpy() for x in inputs)):
        taps = f.solve(*row, taps).taps
        history.append(taps)
    got = sequential[2][[f"tap:{r}" for r in f.regulators]].to_numpy()
    np.testing.assert_array_equal(got, history)
    fresh = [f.solve(*row).taps for row in zip(*(x.to_numpy() for x in inputs))]
    assert fresh != history  # the memory matters in this case


def test_parallel_run_equals_the_sequential_one(inputs, sequential):
    for a, b in zip(sequential, simulate(CFG, *inputs, workers=4)):
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=0, atol=1e-8)


def test_all_checks_pass(inputs, sequential):
    report = summarize(CFG, *inputs, *sequential, 0.0)
    assert all(report["checks"].values()), report
    assert report["n_tap_configurations"] > 1


def test_wrong_request_is_noticed(inputs, sequential):
    p, q, g = (x.copy() for x in inputs)
    p["s76a"] *= 1.001  # a delta constant-current load
    assert not summarize(CFG, p, q, g, *sequential, 0.0)["checks"]["injections_match_request"]
