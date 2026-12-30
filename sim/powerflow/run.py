"""Quasi-static time-series power flow for the whole year (normal operation).

    python -m sim.powerflow.run data_33bus

Writes to data/interim/<feeder>/truth/ (ground truth, never used for training):
    state.parquet         vm:<node>, va:<node>
    measurements.parquet  noise-free value of every candidate measurement
    status.parquet        converged, p_loss, q_loss and the regulator taps, if any
Regulators start every step from the taps of the step before; the year starts at neutral.
Steps that fail keep their row, with NaN values and converged = False.
"""
from __future__ import annotations

import os

# One thread per worker process. Must be set before numpy loads.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from sim.config import Config, interim_dir, load_config
from sim.feeders import load_feeder
from sim.measurement.check import evaluate_arrays
from sim.measurement.hx import all_candidates, measurement_id, solver_values


def _solve_block(args) -> dict[str, np.ndarray]:
    cfg_dict, load_p, load_q, pv_p, timetable = args
    feeder = load_feeder(Config(cfg_dict))
    meas = all_candidates(feeder)
    if timetable is not None:
        states = [feeder.solve(*row, tuple(int(v) for v in t)) for *row, t in zip(load_p, load_q, pv_p, timetable)]
    else:
        states = _solve_chain(feeder, zip(load_p, load_q, pv_p), (0,) * len(feeder.regulators))
    return _pack(states, meas)


def _solve_chain(feeder, rows, taps, known=None) -> list:
    """Solve consecutive steps, handing the taps on. A failed step hands on its start taps.

    With ``known`` (the taps after each step of an earlier run) it stops as soon as a step ends
    on the known taps: from there on the earlier run had the same start taps and inputs.
    """
    states = []
    for k, row in enumerate(rows):
        s = feeder.solve(*row, taps)
        states.append(s)
        if s.converged:
            taps = s.taps
            if known is not None and taps == tuple(known[k]):
                break
    return states


def _pack(states, meas) -> dict[str, np.ndarray]:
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
    feeder = load_feeder(cfg)
    timetable = feeder.schedule(p.index)
    jobs = [(cfg.to_dict(), *(x.to_numpy()[b] for x in (p, q, g)), None if timetable is None else timetable[b])
            for b in blocks]
    if workers == 1:
        parts = [_solve_block(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            parts = list(pool.map(_solve_block, jobs))
    feeder = load_feeder(cfg)  # again: OpenDSS holds one circuit per process
    if feeder.regulators:
        _repair_block_starts(feeder, jobs, parts)
    data = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    ids = [n.id for n in feeder.nodes]
    state = pd.DataFrame(np.hstack([data["vm"], data["va"]]), p.index,
                         [f"vm:{i}" for i in ids] + [f"va:{i}" for i in ids])
    z = pd.DataFrame(data["z"], p.index, [measurement_id(feeder, m) for m in all_candidates(feeder)])
    status = pd.DataFrame(data["status"], p.index, ["converged", "p_loss", "q_loss"])
    status["converged"] = status["converged"].astype(bool)
    for k in range(data["taps"].shape[1]):
        status[feeder.setting_columns[k]] = data["taps"][:, k]
    return state, z, status


def _repair_block_starts(feeder, jobs, parts) -> None:
    """Every block started at neutral taps. Redo its first steps from the true taps, in time
    order, until they meet the stored path, so that the result is that of one sequential run."""
    meas = all_candidates(feeder)
    for before, job, part in zip(parts, jobs[1:], parts[1:]):
        good = np.flatnonzero(before["status"][:, 0])
        start = tuple(before["taps"][good[-1]]) if len(good) else (0,) * len(feeder.regulators)
        fixed = _pack(_solve_chain(feeder, zip(*job[1:4]), start, part["taps"]), meas)
        for key, values in fixed.items():
            part[key][: len(values)] = values


def summarize(cfg: Config, p, q, g, state, z, status, runtime_s: float) -> dict:
    feeder = load_feeder(cfg)
    ok = status["converged"].to_numpy()
    n = feeder.n_nodes
    vm, va = state.to_numpy()[:, :n], state.to_numpy()[:, n:]
    low, high = cfg.require("powerflow.voltage_band_pu")
    limit = cfg.require("powerflow.max_abs_mismatch_pu")

    taps = status[feeder.setting_columns].to_numpy()
    meas = all_candidates(feeder)
    hx = evaluate_arrays(feeder, vm[ok], va[ok], taps[ok], meas, cfg.require("state.ref_vm_in_state"))
    hx_error = np.abs(hx - z.to_numpy()[ok]).max()
    # Injections computed from the solved voltages against the requested load and PV.
    types = np.array([m.type for m in meas])
    s_inj = hx[:, types == "p_inj"] + 1j * hx[:, types == "q_inj"]
    wanted = feeder.requested_injections(*(x.to_numpy()[ok] for x in (p, q, g)), vm[ok], va[ok])
    others = np.setdiff1d(np.arange(n), feeder.source_nodes)
    diff = (s_inj - wanted)[:, others]
    mismatch = max(np.abs(diff.real).max(), np.abs(diff.imag).max())
    drawn = g.to_numpy()[ok].sum() - s_inj.real[:, others].sum()

    vmin, vmax = vm[ok].min(axis=1), vm[ok].max(axis=1)
    times = state.index[ok]
    outside = (vmin < low) | (vmax > high)
    moves = np.abs(np.diff(taps[ok], axis=0))
    regulation = {} if not feeder.regulators else {
        "n_tap_configurations": len(np.unique(taps[ok], axis=0)),
        "share_of_steps_with_a_tap_change": float(moves.any(axis=1).mean()),
        "regulators": {r: {"min_tap": int(t.min()), "max_tap": int(t.max()), "tap_steps_in_year": int(m.sum())}
                       for r, t, m in zip(feeder.regulators, taps[ok].T, moves.T)}}
    if feeder.schedule(state.index) is not None:
        regulation = {"steps_per_topology": np.bincount(taps[:, 0]).tolist()}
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
        "drawn_share_of_requested_load": float(drawn / p.to_numpy()[ok].sum()),
        **regulation,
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
    base = interim_dir(cfg)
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
