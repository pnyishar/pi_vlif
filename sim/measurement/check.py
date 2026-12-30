"""Step 2 check, h(x_true) against the solver: ``python -m sim.measurement.check data_33bus``."""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

from sim.config import REPO_ROOT, Config, load_config
from sim.feeders import load_feeder
from sim.feeders.base import FeederModel
from sim.measurement.hx import MeasurementFunction, all_candidates, solver_values
from sim.seeding import make_rng

MIN_LOAD_PU = 1e-9  # solver noise at nodes without load is smaller


def random_snapshots(feeder: FeederModel, cfg: Config):
    """Yield (load_p, load_q, pv_p). P, Q and PV vary independently at every load and site.

    PV sits at the configured buses, or at ``random_pv_nodes`` new load nodes per snapshot.
    """
    c = cfg.require("hx_check")
    rng = make_rng(cfg.require("seed"), feeder.name, "hx_check")
    n_random = c.get("random_pv_nodes")
    if n_random:
        # Loads are the only elements with an injection, apart from the reference bus.
        st = feeder.solve(feeder.nominal_load_p, feeder.nominal_load_q, np.zeros(feeder.n_nodes))
        head = feeder.nodes[feeder.slack].bus
        sites = [i for i, n in enumerate(feeder.nodes) if n.bus != head and st.p_inj[i] < -MIN_LOAD_PU]
    else:
        sites = [feeder.node_index(b) for b in cfg.require("profiles.pv_buses")]
    installed = cfg.require("profiles.pv_penetration") * feeder.nominal_load_p.sum()
    n_loads = len(feeder.load_ids)
    for _ in range(c["n_snapshots"]):
        p = feeder.nominal_load_p * rng.uniform(*c["load_scale"], n_loads)
        q = feeder.nominal_load_q * rng.uniform(*c["load_scale"], n_loads)
        nodes = rng.choice(sites, n_random, replace=False) if n_random else sites
        pv = np.zeros(feeder.n_nodes)
        pv[nodes] = installed / len(nodes) * rng.uniform(*c["pv_scale"], len(nodes))
        yield p, q, pv


def evaluate(feeder: FeederModel, states, meas, ref_vm_in_state: bool, dtype=torch.float64) -> np.ndarray:
    """h(x_true) for every state, each with the Ybus of its own tap positions."""
    vm, va = np.stack([s.vm for s in states]), np.stack([s.va for s in states])
    return evaluate_arrays(feeder, vm, va, [s.taps for s in states], meas, ref_vm_in_state, dtype)


def evaluate_arrays(feeder: FeederModel, vm, va, taps, meas, ref_vm_in_state: bool, dtype=torch.float64):
    """The same for arrays with one row per state; ``taps`` holds one tuple per row."""
    out = np.empty((len(vm), len(meas)))
    rows: dict[tuple[int, ...], list[int]] = {}
    for k, t in enumerate(taps):
        rows.setdefault(tuple(t), []).append(k)
    for t, at in rows.items():
        h = MeasurementFunction.from_feeder(feeder, meas, ref_vm_in_state, t, dtype)
        out[at] = h(h.pack_state(vm[at], va[at])).numpy()
    return out


def run_checks(cfg: Config) -> dict:
    feeder = load_feeder(cfg)
    limit = cfg.require("hx_check.max_abs_error_pu")
    ref_vm = cfg.require("state.ref_vm_in_state")
    meas = all_candidates(feeder)
    states = [feeder.solve(*s) for s in random_snapshots(feeder, cfg)]
    if not all(s.converged for s in states):
        raise RuntimeError("a random snapshot did not converge")
    z = np.stack([solver_values(s, meas) for s in states])
    err = np.abs(evaluate(feeder, states, meas, ref_vm) - z)
    err32 = np.abs(evaluate(feeder, states, meas, ref_vm, torch.float32) - z)
    types = np.array([m.type for m in meas])
    vm = np.stack([s.vm for s in states])
    taps = np.array([s.taps for s in states])
    report = {
        "feeder": feeder.name,
        "n_snapshots": len(states),
        "n_measurements": len(meas),
        "n_states": 2 * feeder.n_nodes - (1 if ref_vm else 2),
        "vm_range_pu": [float(vm.min()), float(vm.max())],
        "reverse_flow_share": float((z[:, types == "p_flow"] < 0).mean()),
        "limit_pu": limit,
        "max_abs_error": {t: float(err[:, types == t].max()) for t in dict.fromkeys(types)},
        "max_abs_error_float32": float(err32.max()),
        "pass": bool(err.max() < limit),
        "config_hash": cfg.hash(),
    }
    if taps.size:
        # What a single fixed Ybus would cost, to show that the taps have to be tracked.
        one = MeasurementFunction.from_feeder(feeder, meas, ref_vm, states[0].taps)
        fixed = one(one.pack_state(vm, np.stack([s.va for s in states]))).numpy()
        report["n_tap_configurations"] = len({s.taps for s in states})
        report["tap_range"] = {r: [int(a), int(b)] for r, a, b in zip(feeder.regulators, taps.min(0), taps.max(0))}
        report["max_abs_error_if_taps_were_ignored"] = float(np.abs(fixed - z).max())
    return report


def main() -> int:
    report = run_checks(load_config(sys.argv[1]))
    out = REPO_ROOT / "data" / "interim" / report["feeder"] / "step2_checks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
