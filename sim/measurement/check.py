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


def random_snapshots(feeder: FeederModel, cfg: Config):
    """Yield (load_p, load_q, pv_p). P, Q and PV vary independently at every node."""
    c = cfg.require("hx_check")
    rng = make_rng(cfg.require("seed"), feeder.name, "hx_check")
    pv_nodes = [feeder.node_index(b) for b in cfg.require("profiles.pv_buses")]
    installed = cfg.require("profiles.pv_penetration") * feeder.nominal_load_p.sum()
    for _ in range(c["n_snapshots"]):
        p = feeder.nominal_load_p * rng.uniform(*c["load_scale"], feeder.n_nodes)
        q = feeder.nominal_load_q * rng.uniform(*c["load_scale"], feeder.n_nodes)
        pv = np.zeros(feeder.n_nodes)
        pv[pv_nodes] = installed / len(pv_nodes) * rng.uniform(*c["pv_scale"], len(pv_nodes))
        yield p, q, pv


def run_checks(cfg: Config) -> dict:
    feeder = load_feeder(cfg)
    limit = cfg.require("hx_check.max_abs_error_pu")
    meas = all_candidates(feeder)
    h = MeasurementFunction.from_feeder(feeder, meas, cfg.require("state.ref_vm_in_state"))
    states = [feeder.solve(*s) for s in random_snapshots(feeder, cfg)]
    if not all(s.converged for s in states):
        raise RuntimeError("a random snapshot did not converge")
    x = h.pack_state(np.stack([s.vm for s in states]), np.stack([s.va for s in states]))
    z = np.stack([solver_values(s, meas) for s in states])
    err = np.abs(h(x).numpy() - z)
    h32 = MeasurementFunction.from_feeder(
        feeder, meas, cfg.require("state.ref_vm_in_state"), dtype=torch.float32)
    err32 = np.abs(h32(x.float()).numpy() - z)
    types = np.array([m.type for m in meas])
    vm = np.stack([s.vm for s in states])
    return {
        "feeder": feeder.name,
        "n_snapshots": len(states),
        "n_measurements": len(meas),
        "n_states": h.n_states,
        "vm_range_pu": [float(vm.min()), float(vm.max())],
        "reverse_flow_share": float((z[:, types == "p_flow"] < 0).mean()),
        "limit_pu": limit,
        "max_abs_error": {t: float(err[:, types == t].max()) for t in dict.fromkeys(types)},
        "max_abs_error_float32": float(err32.max()),
        "pass": bool(err.max() < limit),
        "config_hash": cfg.hash(),
    }


def main() -> int:
    report = run_checks(load_config(sys.argv[1]))
    out = REPO_ROOT / "data" / "interim" / report["feeder"] / "step2_checks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
