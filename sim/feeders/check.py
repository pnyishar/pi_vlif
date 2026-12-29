"""Step 1 checks: ``python -m sim.feeders.check data_33bus``."""
from __future__ import annotations

import json
import sys

import networkx as nx
import numpy as np

from sim.config import REPO_ROOT, Config, load_config
from sim.feeders import load_feeder


def run_checks(cfg: Config) -> dict:
    f = load_feeder(cfg)
    exp = cfg.require("feeder.expected")
    st = f.solve(f.nominal_load_p, f.nominal_load_q, np.zeros(f.n_nodes))
    s = f.s_base_mva
    g = f.graph()
    ties = [b for b in f.branches if b.is_tie]
    v_bus = int(f.nodes[int(np.argmin(st.vm))].bus)

    def near(value, key, tol):
        return abs(value - exp[key]) <= tol

    p, q = f.nominal_load_p.sum() * s, f.nominal_load_q.sum() * s
    loss = st.p_loss * s * 1e3
    rows = {
        "converged": (st.converged, st.converged),
        "total_load_mw": (p, near(p, "total_load_mw", exp["load_rel_tol"] * exp["total_load_mw"])),
        "total_load_mvar": (q, near(q, "total_load_mvar", exp["load_rel_tol"] * exp["total_load_mvar"])),
        "losses_kw": (loss, near(loss, "losses_kw", exp["losses_rel_tol"] * exp["losses_kw"])),
        "min_voltage_pu": (float(st.vm.min()), near(st.vm.min(), "min_voltage_pu", exp["min_voltage_abs_tol_pu"])),
        "min_voltage_bus": (v_bus, v_bus == exp["min_voltage_bus"]),
        "tie_lines_open": ([b.id for b in ties], len(ties) == len(cfg.require("feeder.tie_lines")) and not any(b.in_service for b in ties)),
        "radial_and_connected": (nx.is_tree(g), nx.is_tree(g)),
    }
    return {
        "feeder": f.name,
        "s_base_mva": s,
        "v_base_kv": sorted(set(f.v_base_kv.tolist())),
        "reference_bus": f.nodes[f.slack].bus,
        "n_nodes": f.n_nodes,
        "n_branches_active": len(f.active_branches),
        "n_branches_total": len(f.branches),
        "config_hash": cfg.hash(),
        "checks": {k: {"value": v, "pass": bool(ok)} for k, (v, ok) in rows.items()},
    }


def main() -> int:
    cfg = load_config(sys.argv[1])
    report = run_checks(cfg)
    out = REPO_ROOT / "data" / "interim" / report["feeder"] / "step1_checks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if all(c["pass"] for c in report["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
