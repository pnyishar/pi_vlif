"""Step 5: noisy measurements, missing-data mask and observability.

    python -m sim.measurement.build data_33bus

Writes measurements/z.parquet, measurements/missing.parquet and measurements/sensors.json.
The noise goes to truth/noise.parquet, because z - noise is the true value.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import torch

from sim.config import interim_dir, load_config
from sim.feeders import load_feeder
from sim.measurement.hx import MeasurementFunction
from sim.measurement.placement import (describe, draw_missing_mask, draw_noise, place_sensors,
                                       sensor_sigma, training_rows)


def observability(h: MeasurementFunction, x: torch.Tensor, sigma: np.ndarray) -> dict:
    """Rank and conditioning of the weighted Jacobian H / sigma."""
    hw = h.jacobian(x).numpy() / sigma[:, None]
    s = np.linalg.svd(hw, compute_uv=False)
    rank = int((s > s[0] * max(hw.shape) * np.finfo(float).eps).sum())
    return {"rank": rank, "condition_number": float(s[0] / s[-1])}


def main() -> int:
    cfg = load_config(sys.argv[1])
    feeder = load_feeder(cfg)
    base = interim_dir(cfg)
    truth = pd.read_parquet(base / "truth" / "measurements.parquet")
    state = pd.read_parquet(base / "truth" / "state.parquet").to_numpy()
    load = pd.read_parquet(base / "load_p.parquet").sum(axis=1).to_numpy()

    sensors = place_sensors(feeder, cfg)
    ids = [d["id"] for d in describe(feeder, sensors, np.zeros(len(sensors)))]
    z_true = truth[ids].to_numpy()
    sigma = sensor_sigma(sensors, z_true[training_rows(truth.index, cfg)], cfg)
    noise = draw_noise(sensors, sigma, len(truth), cfg, feeder.name)
    missing = draw_missing_mask(sensors, len(truth), cfg, feeder.name)
    z = np.where(missing, np.nan, z_true + noise)

    status = pd.read_parquet(base / "truth" / "status.parquet")
    taps = status[feeder.setting_columns].to_numpy()
    n = feeder.n_nodes

    def observe(i: int) -> dict:
        h = MeasurementFunction.from_feeder(feeder, [s.measurement for s in sensors],
                                            cfg.require("state.ref_vm_in_state"), tuple(taps[i]))
        return {"n_states": h.n_states} | observability(h, h.pack_state(state[i, :n], state[i, n:]), sigma)

    order = np.argsort(load)
    states = {"median_load": order[len(order) // 2], "minimum_load": order[0], "peak_load": order[-1]}
    if feeder.schedule(truth.index) is not None:  # also after the switching
        after = np.flatnonzero(taps[:, 0] == 1)
        states["peak_load_new_topology"] = after[np.argmax(load[after])]
    obs = {k: {"time": str(truth.index[i])} | observe(i) for k, i in states.items()}

    real = np.array([s.device != "virtual" for s in sensors])
    unit = noise[:, real] / sigma[real]
    m = len(sensors)
    n_states = obs["median_load"]["n_states"]
    virtual_error = np.abs(z_true[:, ~real]).max() if (~real).any() else 0.0
    sem = 1 / np.sqrt(len(z))
    checks = {
        "observable": all(o["rank"] == n_states for o in obs.values()),
        "virtual_measurements_hold": bool(virtual_error < cfg.require("powerflow.max_abs_mismatch_pu")),
        "sigma_positive": bool((sigma > 0).all()),
        # Five standard errors, for the mean and for the standard deviation of each sensor.
        "noise_mean_is_zero": bool(np.abs(unit.mean(axis=0)).max() < 5 * sem),
        "noise_std_is_sigma": bool(np.abs(unit.std(axis=0) - 1).max() < 5 * sem / np.sqrt(2)),
        "nan_only_where_missing": bool((np.isnan(z) == missing).all()),
    }
    rows = describe(feeder, sensors, sigma)
    by_type = pd.DataFrame(rows).groupby(["device", "type"])["sigma"].agg(["count", "min", "max"])
    report = {
        "feeder": feeder.name, "m": m, "n": n_states, "redundancy": m / n_states,
        "m_metered": int(real.sum()), "m_virtual": int((~real).sum()),
        # Virtual measurements act as constraints, so this is the ratio an operator would quote.
        "metered_redundancy": float(real.sum() / (n_states - (~real).sum())),
        "max_true_value_at_virtual_pu": float(virtual_error),
        "degrees_of_freedom": m - n_states, "observability": obs,
        "sensors": {f"{d}/{t}": r.to_dict() for (d, t), r in by_type.iterrows()},
        "sigma_at_floor": [r["id"] for r in rows if r["sigma"] == cfg.require("measurement.noise.floor_pu") * cfg.require("measurement.noise").get("scale", 1.0)],
        "voltage_meter_buses": list(dict.fromkeys(r["bus"] for r in rows if r["type"] == "v_mag")),
        "missing_share": float(missing.mean()), "checks": checks, "config_hash": cfg.hash(),
    }
    out = base / "measurements"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(z, truth.index, ids).to_parquet(out / "z.parquet")
    pd.DataFrame(missing, truth.index, ids).to_parquet(out / "missing.parquet")
    (out / "sensors.json").write_text(json.dumps(rows, indent=2))
    pd.DataFrame(noise, truth.index, ids).to_parquet(base / "truth" / "noise.parquet")
    (base / "step5_checks.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
