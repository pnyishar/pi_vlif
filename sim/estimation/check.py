"""Step 6 checks on normal operation: ``python -m sim.estimation.check data_33bus``."""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from sim.config import REPO_ROOT, Config, load_config
from sim.estimation.wls import WLSEstimator, results_frame
from sim.feeders import load_feeder
from sim.feeders.base import FeederModel
from sim.measurement.hx import MeasurementFunction, measurement_id
from sim.measurement.placement import place_sensors
from sim.seeding import make_rng


def build_estimator(feeder: FeederModel, cfg: Config, base) -> tuple[WLSEstimator, list[str]]:
    """Estimator for the saved sensors. Fails if sensors.json does not match the config."""
    sensors = place_sensors(feeder, cfg)
    saved = json.loads((base / "measurements" / "sensors.json").read_text())
    ids = [s["id"] for s in saved]
    if ids != [measurement_id(feeder, s.measurement) for s in sensors]:
        raise RuntimeError("sensors.json is out of date, rerun sim.measurement.build")
    h = MeasurementFunction.from_feeder(feeder, [s.measurement for s in sensors],
                                        cfg.require("state.ref_vm_in_state"))
    return WLSEstimator(h, np.array([s["sigma"] for s in saved]), cfg), ids


def block_starts(n_total: int, n_blocks: int, length: int, rng: np.random.Generator) -> np.ndarray:
    """Starts of non-overlapping blocks, one in each equal part of the year."""
    part = n_total // n_blocks
    return np.arange(n_blocks) * part + rng.integers(0, part - length + 1, n_blocks)


def main() -> int:
    cfg = load_config(sys.argv[1])
    feeder = load_feeder(cfg)
    base = REPO_ROOT / "data" / "interim" / feeder.name
    est, ids = build_estimator(feeder, cfg, base)
    z = pd.read_parquet(base / "measurements" / "z.parquet")
    truth = pd.read_parquet(base / "truth" / "state.parquet").to_numpy()
    c = cfg.require("estimation.check")

    length = c["n_steps"] // c["n_blocks"]
    rng = make_rng(cfg.require("seed"), feeder.name, "estimation_check")
    rows = np.concatenate([np.arange(s, s + length) for s in block_starts(len(z), c["n_blocks"], length, rng)])
    start = time.perf_counter()
    results = []
    for block in rows.reshape(c["n_blocks"], length):
        results += est.run(z.to_numpy()[block])
    seconds = time.perf_counter() - start

    frame = results_frame(results, z.index[rows], ids)
    ok = frame["converged"].to_numpy()
    x_hat = np.stack([e.x for e in results])[ok]
    vm, va = (t.numpy() for t in est.h.unpack_state(torch.from_numpy(x_hat)))
    n = feeder.n_nodes
    e_vm, e_va = vm - truth[rows][ok][:, :n], va - truth[rows][ok][:, n:]
    dof = int(frame["dof"].iloc[0])
    chi2_rate = float(frame["chi2_alarm"].mean())
    low, high = c["false_alarm_range"]
    report = {
        "feeder": feeder.name, "n_steps": len(frame), "dof": dof,
        "convergence_rate": float(ok.mean()),
        "iterations_mean": float(frame["iterations"].mean()), "iterations_max": int(frame["iterations"].max()),
        "rmse_vm_pu": float(np.sqrt((e_vm**2).mean())), "rmse_va_rad": float(np.sqrt((e_va**2).mean())),
        "max_abs_error_vm_pu": float(np.abs(e_vm).max()), "max_abs_error_va_rad": float(np.abs(e_va).max()),
        "J_mean": float(frame["J"].mean()), "J_variance": float(frame["J"].var()),
        "J_expected_mean": dof, "J_expected_variance": 2 * dof,
        "chi2_threshold": float(frame["chi2_threshold"].iloc[0]),
        "chi2_false_alarm_rate": chi2_rate,
        "lnr_false_alarm_rate": float(frame["lnr_alarm"].mean()),
        "critical_measurements": [i for i, v in zip(ids, results[0].normalized) if np.isnan(v)],
        "ms_per_step": 1e3 * seconds / len(frame),
        "checks": {
            "convergence": bool(ok.mean() >= c["min_convergence_rate"]),
            "chi2_false_alarm_rate": bool(low <= chi2_rate <= high),
        },
        "config_hash": cfg.hash(),
    }
    out = base / "estimation"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out / "normal_check.parquet")
    (base / "step6_checks.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if all(report["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
