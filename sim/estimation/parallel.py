"""Run the estimator over many steps in several processes.

    python -m sim.estimation.parallel data_33bus     # clean estimates of the test months
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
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


def _job(args) -> tuple[pd.DataFrame, np.ndarray]:
    from sim.estimation.wls import results_frame

    est, ids = _estimator
    results = est.run(*args)
    return results_frame(results, None, ids), np.stack([e.x for e in results])


def read_taps(base: Path) -> np.ndarray:
    """Regulator taps, steps x regulators. No columns on a feeder without regulators."""
    status = pd.read_parquet(base / "truth" / "status.parquet")
    return status[[c for c in status if c.startswith("tap:")]].to_numpy(dtype=int)


def estimate_blocks(cfg: Config, base: Path, blocks: list[np.ndarray],
                    taps: list[np.ndarray] | None = None) -> list[tuple[pd.DataFrame, np.ndarray]]:
    """Estimate each block of consecutive steps; returns (scalar results, states) per block.

    ``taps`` has one array per block and may be left out on a feeder without regulators."""
    if taps is None:
        taps = [np.empty((len(b), 0), dtype=int) for b in blocks]
    workers = cfg.require("estimation").get("workers", cfg.require("powerflow.workers"))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                             initializer=_start, initargs=(cfg.to_dict(), str(base))) as pool:
        return list(pool.map(_job, zip(blocks, taps, strict=True)))


def main() -> int:
    cfg = load_config(sys.argv[1])
    base = REPO_ROOT / "data" / "interim" / cfg.require("feeder.name")
    z = pd.read_parquet(base / "measurements" / "z.parquet")
    test = z.index.month.isin(cfg.require("splits.test_months"))
    z, taps, n = z[test], read_taps(base)[test], 4 * cfg.require("powerflow.workers")
    parts = estimate_blocks(cfg, base, np.array_split(z.to_numpy(), n), np.array_split(taps, n))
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
