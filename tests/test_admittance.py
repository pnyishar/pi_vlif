import numpy as np
import pytest

from sim.assemble.admittance import load_admittances, save_admittances
from sim.config import REPO_ROOT, load_config
from sim.feeders import load_feeder


def test_single_network_round_trip(tmp_path):
    f = load_feeder(load_config("data_33bus"))
    save_admittances(tmp_path / "Y.npz", f, np.empty((1, 0), int))
    ybus, yf = load_admittances(tmp_path / "Y.npz")
    assert (ybus != f.ybus()).nnz == 0 and (yf != f.yf()).nnz == 0


def test_every_tap_configuration_round_trip(tmp_path):
    cfg = load_config("data_123bus")
    if not (REPO_ROOT / cfg.require("feeder.master_dss")).is_file():
        pytest.skip("the OpenDSS files are not in data/raw")
    f = load_feeder(cfg)
    taps = np.array([[0] * 7, [6, 0, 2, 0, 8, 2, 5], [-1, 3, 0, 1, 0, -4, 2]])
    save_admittances(tmp_path / "Y.npz", f, taps)
    with np.load(tmp_path / "Y.npz") as saved:
        np.testing.assert_array_equal(saved["tap_configurations"], taps)
        assert saved["regulators"].tolist() == f.regulators
    for k, t in enumerate(taps):
        ybus, yf = load_admittances(tmp_path / "Y.npz", k)
        np.testing.assert_array_equal(ybus.toarray(), f.ybus(tuple(t)).toarray())
        np.testing.assert_array_equal(yf.toarray(), f.yf(tuple(t)).toarray())
