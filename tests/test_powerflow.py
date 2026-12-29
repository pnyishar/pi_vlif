import numpy as np
import pandas as pd
import pytest

from sim.config import load_config
from sim.feeders import load_feeder
from sim.powerflow.run import simulate, summarize


@pytest.fixture(scope="module")
def cfg():
    return load_config("data_33bus")


@pytest.fixture(scope="module")
def inputs(cfg):
    f = load_feeder(cfg)
    idx = pd.date_range("2018-01-01", periods=7, freq="15min")
    scale = np.random.default_rng(0).uniform(0.2, 0.9, (7, 1))
    cols = [n.id for n in f.nodes]
    p = pd.DataFrame(f.nominal_load_p * scale, idx, cols)
    q = pd.DataFrame(f.nominal_load_q * scale, idx, cols)
    g = p * 0.0
    g["18"] = 0.02
    return p, q, g


def test_split_does_not_change_results(cfg, inputs):
    one, three = simulate(cfg, *inputs, workers=1), simulate(cfg, *inputs, workers=3)
    for a, b in zip(one, three):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    report = summarize(cfg, *inputs, *one, 0.0)
    assert all(report["checks"].values())
    assert one[1]["p_inj:18"].iloc[0] == pytest.approx(0.02 - inputs[0]["18"].iloc[0], abs=1e-9)


def test_failed_step_is_kept_and_reported(cfg, inputs):
    p, q, g = (x.copy() for x in inputs)
    p.iloc[3] *= 100
    state, z, status = simulate(cfg, p, q, g, workers=1)
    assert len(state) == len(p)
    assert status["converged"].tolist() == [True] * 3 + [False] + [True] * 3
    assert state.iloc[3].isna().all() and z.iloc[3].isna().all()
    report = summarize(cfg, p, q, g, state, z, status, 0.0)
    assert not report["checks"]["all_converged"]
    assert report["failed_steps"] == [str(p.index[3])]


def test_mismatched_time_index_is_rejected(cfg, inputs):
    p, q, g = inputs
    with pytest.raises(ValueError):
        simulate(cfg, p, q.iloc[1:], g, workers=1)
