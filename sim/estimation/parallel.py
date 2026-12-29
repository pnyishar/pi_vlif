"""Run the estimator over many steps in several processes.

    python -m sim.estimation.parallel data_33bus     # clean estimates of the test months
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one thread per worker process

import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from sim.config import REPO_ROOT, Config, load_config

_estimator = None


def _start(cfg_dict: dict, base: str) -> None:
    global _estimator
    import torch

    from sim.estimation.check import build_estimator
    from sim.feeders import load_feeder

    torch.set_num_threads(1)
    cfg = Config(cfg_dict)
    _estimator = build_estimator(load_feeder(cfg), cfg, Path(base))


def _job(z: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    from sim.estimation.wls import results_frame

    est, ids = _estimator
    results = est.run(z)
    return results_frame(results, None, ids), np.stack([e.x for e in results])


def estimate_blocks(cfg: Config, base: Path, blocks: list[np.ndarray]) -> list[tuple[pd.DataFrame, np.ndarray]]:
    """Estimate each block of consecutive steps; returns (scalar results, states) per block."""
    with ProcessPoolExecutor(cfg.require("powerflow.workers"), mp_context=get_context("spawn"),
                             initializer=_start, initargs=(cfg.to_dict(), str(base))) as pool:
        return list(pool.map(_job, blocks))


def main() -> int:
    cfg = load_config(sys.argv[1])
    base = REPO_ROOT / "data" / "interim" / cfg.require("feeder.name")
    z = pd.read_parquet(base / "measurements" / "z.parquet")
    z = z[z.index.month.isin(cfg.require("splits.test_months"))]
    parts = estimate_blocks(cfg, base, np.array_split(z.to_numpy(), 4 * cfg.require("powerflow.workers")))
    frame = pd.concat([p[0] for p in parts]).set_index(z.index)
    x = pd.DataFrame(np.vstack([p[1] for p in parts]), z.index)
    x.columns = [f"x{i}" for i in x.columns]
    out = base / "estimation"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out / "clean_test.parquet")
    x.to_parquet(out / "clean_test_states.parquet")
    print(f"{len(frame)} steps, converged {frame.converged.mean():.4%}, "
          f"chi2 alarms {frame.chi2_alarm.mean():.3%}, LNR alarms {frame.lnr_alarm.mean():.3%}")
    return 0 if frame.converged.all() else 1


if __name__ == "__main__":
    raise SystemExit(main())
