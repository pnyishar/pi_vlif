"""pip check misses undeclared binary limits, e.g. pyarrow 27 with numpy 1.x."""
import numpy as np
import pandas as pd
import scipy.linalg
import torch


def test_compiled_packages_work_together(tmp_path):
    frame = pd.DataFrame({"a": np.arange(3.0)})
    frame.to_parquet(tmp_path / "x.parquet")
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "x.parquet"), frame)
    assert torch.from_numpy(frame["a"].to_numpy()).sum().item() == 3.0
    np.testing.assert_allclose(scipy.linalg.inv(np.eye(2) * 2), np.eye(2) / 2)


def test_other_required_packages_import():
    import matplotlib  # noqa: F401
    import numba  # noqa: F401
    import opendssdirect  # noqa: F401
    import pandapower  # noqa: F401
