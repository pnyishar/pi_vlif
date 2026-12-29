"""Quasi-static time-series power flow for the whole year (normal operation).

    python -m sim.powerflow.run data_33bus

Writes to data/interim/<feeder>/truth/ (ground truth, never used for training):
    state.parquet         vm:<node>, va:<node>
    measurements.parquet  noise-free value of every candidate measurement
    status.parquet        converged, p_loss, q_loss and the regulator taps, if any
Steps that fail keep their row, with NaN values and converged = False.
"""
from __future__ import annotations

import os

# One thread per worker process. Must be set before numpy loads.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from sim.config import REPO_ROOT, Config, load_config
from sim.feeders import load_feeder
from sim.measurement.hx import (MeasurementFunction, all_candidates, measurement_id,
                                solver_values)


def _solve_block(args) -> dict[str, np.ndarray]:
    cfg_dict, load_p, load_q, pv_p = args
    feeder = load_feeder(Config(cfg_dict))
    meas = all_candidates(feeder)
    states = [feeder.solve(*row) for row in zip(load_p, load_q, pv_p)]
    return {
        "vm": np.stack([s.vm for s in states]),
        "va": np.stack([s.va for s in states]),
        "z": np.stack([solver_values(s, meas) for s in states]),
        "status": np.array([(s.converged, s.p_loss, s.q_loss) for s in states], dtype=float),
        "taps": np.array([s.taps for s in states], dtype=int).reshape(len(states), -1),
    }


def simulate(cfg: Config, p: pd.DataFrame, q: pd.DataFrame, g: pd.DataFrame, workers: int):
    """Return (state, measurements, status) frames with the index of the inputs."""
    if not (p.index.equals(q.index) and p.index.equals(g.index)):
        raise ValueError("load and PV series have different time steps")
    blocks = np.array_split(np.arange(len(p)), min(workers, len(p)))
    jobs = [(cfg.to_dict(), *(x.to_numpy()[b] for x in (p, q, g))) for b in blocks]
    if workers == 1:
        parts = [_solve_block(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            parts = list(pool.map(_solve_block, jobs))
    data = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}

    feeder = load_feeder(cfg)
    ids = [n.id for n in feeder.nodes]
    state = pd.DataFrame(np.hstack([data["vm"], data["va"]]), p.index,
                         [f"vm:{i}" for i in ids] + [f"va:{i}" for i in ids])
    z = pd.DataFrame(data["z"], p.index, [measurement_id(feeder, m) for m in all_candidates(feeder)])
    status = pd.DataFrame(data["status"], p.index, ["converged", "p_loss", "q_loss"])
    status["converged"] = status["converged"].astype(bool)
    for k in range(data["taps"].shape[1]):
        status[f"tap:{k}"] = data["taps"][:, k]
    return state, z, status


def summarize(cfg: Config, p, q, g, state, z, status, runtime_s: float) -> dict:
    feeder = load_feeder(cfg)
    ok = status["converged"].to_numpy()
    n = feeder.n_nodes
    vm, va = state.to_numpy()[:, :n], state.to_numpy()[:, n:]
    low, high = cfg.require("powerflow.voltage_band_pu")
    limit = cfg.require("powerflow.max_abs_mismatch_pu")

    h = MeasurementFunction.from_feeder(feeder, all_candidates(feeder), cfg.require("state.ref_vm_in_state"))
    hx_error = np.abs(h(h.pack_state(vm[ok], va[ok])).numpy() - z.to_numpy()[ok]).max()
    # Injections computed from the solved voltages against the requested load and PV.
    v = vm * np.exp(1j * va)
    s_inj = v * np.conj((feeder.ybus() @ v.T).T)
    wanted = (g - p).to_numpy() - 1j * q.to_numpy()
    others = np.arange(n) != feeder.slack
    diff = (s_inj - wanted)[ok][:, others]
    mismatch = max(np.abs(diff.real).max(), np.abs(diff.imag).max())

    vmin, vmax = vm[ok].min(axis=1), vm[ok].max(axis=1)
    times = state.index[ok]
    outside = (vmin < low) | (vmax > high)
    return {
        "feeder": feeder.name,
        "n_steps": len(state),
        "failed_steps": [str(t) for t in state.index[~ok]],
        "vm_min_pu": float(vmin.min()), "vm_min_time": str(times[vmin.argmin()]),
        "vm_min_bus": feeder.nodes[int(vm[ok].min(axis=0).argmin())].id,
        "vm_max_pu": float(vmax.max()), "vm_max_time": str(times[vmax.argmax()]),
        "vm_max_bus": feeder.nodes[int(vm[ok].max(axis=0).argmax())].id,
        "steps_outside_band": int(outside.sum()),
        "share_outside_band": float(outside.mean()),
        "steps_below_band": int((vmin < low).sum()), "steps_above_band": int((vmax > high).sum()),
        "loss_energy_share_of_load": float(status["p_loss"].sum() / p.sum().sum()),
        "max_hx_error_pu": float(hx_error), "max_injection_mismatch_pu": float(mismatch),
        "runtime_s": round(runtime_s, 1),
        "checks": {
            "all_converged": bool(ok.all()),
            "step_count_matches_profiles": len(state) == len(p),
            "hx_matches_solver": bool(hx_error < limit),
            "injections_match_request": bool(mismatch < limit),
        },
        "config_hash": cfg.hash(),
    }


def main() -> int:
    cfg = load_config(sys.argv[1])
    base = REPO_ROOT / "data" / "interim" / cfg.require("feeder.name")
    p, q, g = (pd.read_parquet(base / f"{x}.parquet") for x in ("load_p", "load_q", "pv_p"))
    start = time.perf_counter()
    state, z, status = simulate(cfg, p, q, g, cfg.require("powerflow.workers"))
    report = summarize(cfg, p, q, g, state, z, status, time.perf_counter() - start)
    out = base / "truth"
    out.mkdir(parents=True, exist_ok=True)
    state.to_parquet(out / "state.parquet")
    z.to_parquet(out / "measurements.parquet")
    status.to_parquet(out / "status.parquet")
    (base / "step4_checks.json").write_text(json.dumps(report, indent=2))
    from sim.powerflow.plot import plot_voltage_range

    plot_voltage_range(cfg, state, base / "step4_voltage.png")
    print(json.dumps(report, indent=2))
    return 0 if all(report["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
