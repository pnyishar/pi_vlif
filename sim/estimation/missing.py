"""Remove readings from the base case and run the state estimator again on what is left.

    python -m sim.estimation.missing data_33bus:missing_10_random

Writes measurements/missing.parquet (z.parquet keeps the complete readings, from which the attacks
are made) and estimation/missing_test.parquet, the clean estimates of the test months.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from sim.config import interim_dir, load_config
from sim.estimation.parallel import estimate_blocks, read_taps
from sim.feeders import load_feeder
from sim.measurement.placement import draw_missing_mask, place_sensors


def main() -> int:
    cfg = load_config(sys.argv[1])
    feeder, base = load_feeder(cfg), interim_dir(cfg)
    sensors = place_sensors(feeder, cfg)
    z = pd.read_parquet(base / "measurements" / "z.parquet")
    missing = draw_missing_mask(feeder, sensors, len(z), cfg)
    pd.DataFrame(missing, z.index, z.columns).to_parquet(base / "measurements" / "missing.parquet")

    test = z.index.month.isin(cfg.require("splits.test_months"))
    left, n = np.where(missing, np.nan, z.to_numpy())[test], 4 * cfg.require("powerflow.workers")
    parts = estimate_blocks(cfg, base, np.array_split(left, n), np.array_split(read_taps(base)[test], n))
    frame = pd.concat([p[0] for p in parts]).set_index(z.index[test])
    frame.to_parquet(base / "estimation" / "missing_test.parquet")

    truth = pd.read_parquet(base / "truth" / "state.parquet").to_numpy()[test]
    x = np.vstack([p[1] for p in parts])
    seen, ok = frame["observable"].to_numpy(), frame["converged"].to_numpy()
    vm = x[ok][:, -feeder.n_nodes:]  # |V| comes last in the state; with |V| of the reference bus it is complete
    error = np.abs(vm - truth[ok][:, : feeder.n_nodes]) if cfg.require("state.ref_vm_in_state") else np.array([np.nan])
    real = np.array([s.device != "virtual" for s in sensors])
    share, low_high = missing[:, real].mean(), cfg.require("estimation.check.false_alarm_range")
    rate = float(frame["chi2_alarm"][ok].mean())
    spread = 5 * np.sqrt(0.01 * 0.99 / ok.sum())  # few steps are left at a high loss
    report = {
        "missing_share": float(share), "observable_share": float(seen.mean()),
        "estimated_share": float(ok.mean()), "estimated_steps": int(ok.sum()),
        "chi2_false_alarm_rate": rate, "lnr_false_alarm_rate": float(frame["lnr_alarm"][ok].mean()),
        "vm_error_pu": {"median": float(np.median(error)), "p99": float(np.quantile(error, 0.99)), "max": float(error.max())},
        "dof": {"min": int(frame["dof"][ok].min()), "mean": float(frame["dof"][ok].mean())},
        "checks": {
            "missing_share": bool(abs(share - cfg.require("measurement.missing_fraction")) < 0.01),
            "chi2_false_alarm_rate": bool(low_high[0] - spread <= rate <= low_high[1] + spread),
        }, "config_hash": cfg.hash(),
    }
    (base / "missing_checks.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if all(report["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
