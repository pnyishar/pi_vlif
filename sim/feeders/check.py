"""Step 1 checks: ``python -m sim.feeders.check data_33bus`` (or ``data_123bus``)."""
from __future__ import annotations

import json
import sys

import networkx as nx
import numpy as np

from sim.config import REPO_ROOT, Config, load_config
from sim.feeders import load_feeder


def run_checks(cfg: Config) -> dict:
    return _check_123(cfg) if cfg.require("feeder.name") == "ieee123" else _check_33(cfg)


def kcl_errors(f, st) -> tuple[float, float]:
    """Largest mismatch of Ybus and Yf against the solver's own injections and flows, p.u."""
    v = st.vm * np.exp(1j * st.va)
    s = v * np.conj(f.ybus(st.taps) @ v)
    flow = v[[b.from_node for b in f.active_branches]] * np.conj(f.yf(st.taps) @ v)
    return (float(np.abs(s - (st.p_inj + 1j * st.q_inj)).max()),
            float(np.abs(flow - (st.p_from + 1j * st.q_from)).max()))


def _voltage_summary(f, st) -> dict:
    low, high = int(st.vm.argmin()), int(st.vm.argmax())
    return {"taps": dict(zip(f.regulators, st.taps)),
            "min_voltage_pu": float(st.vm[low]), "min_voltage_node": f.nodes[low].id,
            "max_voltage_pu": float(st.vm[high]), "max_voltage_node": f.nodes[high].id,
            "losses_kw": st.p_loss * f.s_base_mva * 1e3,
            "source_kw": float(st.p_inj[[i for i, n in enumerate(f.nodes) if n.bus == f.nodes[f.slack].bus]].sum()) * f.s_base_mva * 1e3}


def _omission_effect(cfg: Config) -> tuple[float, list[str]]:
    """Largest voltage change (p.u., as phasors) caused by the omitted transformers, and the lost nodes."""
    data = cfg.to_dict()
    data["feeder"]["omitted_transformers"] = []
    volts = []
    for c in (Config(data), cfg):  # one at a time: OpenDSS holds a single circuit
        f = load_feeder(c)
        st = f.solve(f.nominal_load_p, f.nominal_load_q, np.zeros(f.n_nodes))
        volts.append(dict(zip((n.id for n in f.nodes), st.vm * np.exp(1j * st.va))))
    full, kept = volts
    return max(abs(full[n] - kept[n]) for n in kept), sorted(set(full) - set(kept))


def _check_123(cfg: Config) -> dict:
    effect, omitted = _omission_effect(cfg)
    f = load_feeder(cfg)
    exp, s = cfg.require("feeder.expected"), f.s_base_mva
    pv = np.zeros(f.n_nodes)
    own = f.solve(f.nominal_load_p, f.nominal_load_q, pv)
    reference = cfg.require("feeder.reference_taps")
    ref = f.solve(f.nominal_load_p, f.nominal_load_q, pv, tuple(reference[r] for r in f.regulators), hold_taps=True)
    p = float(f.nominal_load_p.sum()) * s
    kcl, flow = kcl_errors(f, own)
    dv = float(np.abs(own.vm - ref.vm).max())
    n_bus, n_edge, reached = len(f.bus_phases()), len(f.bus_edges()), len(f.distance_order())
    rows = {
        "converged": (own.converged and ref.converged,) * 2,
        "total_load_mw": (p, abs(p - exp["total_load_mw"]) <= exp["load_rel_tol"] * exp["total_load_mw"]),
        "ybus_matches_injections_pu": (kcl, kcl < exp["kcl_max_mismatch_pu"]),
        "yf_matches_flows_pu": (flow, flow < exp["kcl_max_mismatch_pu"]),
        "own_control_vs_reference_taps_pu": (dv, dv <= exp["max_voltage_difference_pu"]),
        "effect_of_omitted_nodes_pu": (float(effect), effect <= exp["max_omission_effect_pu"]),
        "radial_and_connected": (f"{n_bus} buses, {n_edge} edges", reached == n_bus and n_edge == n_bus - 1),
    }
    phases = f.bus_phases()
    return {
        "feeder": f.name, "s_base_mva": s, "v_base_kv": sorted({round(v, 4) for v in f.v_base_kv}),
        "omitted_nodes": omitted,
        "reference_node": f.nodes[f.slack].id, "n_buses": n_bus, "n_nodes": f.n_nodes,
        "buses_by_phase_count": {k: sum(len(v) == k for v in phases.values()) for k in (1, 2, 3)},
        "n_branch_conductors": len(f.active_branches), "n_loads": len(f.load_ids),
        "total_load_mvar": float(f.nominal_load_q.sum()) * s,
        "own_regulator_control": _voltage_summary(f, own), "reference_taps": _voltage_summary(f, ref),
        "phases_per_bus": phases, "config_hash": cfg.hash(),
        "checks": {k: {"value": v, "pass": bool(ok)} for k, (v, ok) in rows.items()},
    }


def _check_33(cfg: Config) -> dict:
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
    shown = {k: v for k, v in report.items() if k != "phases_per_bus"}  # long; see the file
    print(json.dumps(shown, indent=2))
    return 0 if all(c["pass"] for c in report["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
