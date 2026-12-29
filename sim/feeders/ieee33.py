"""IEEE 33-bus (Baran-Wu) feeder on pandapower.

Bus numbering: paper bus k (1-based) = pandapower bus k - 1 (0-based). Node index
equals the pandapower bus index, and ``Node.bus`` holds the paper number.
"""
from __future__ import annotations

import numpy as np
import pandapower as pp
import pandapower.networks as pn
import scipy.sparse as sp
from pandapower.powerflow import LoadflowNotConverged

from sim.config import Config
from sim.feeders.base import Branch, FeederModel, Node, TrueState


def paper_to_pp(bus: int) -> int:
    return int(bus) - 1


def pp_to_paper(bus: int) -> int:
    return int(bus) + 1


class IEEE33Feeder(FeederModel):
    def __init__(self, cfg: Config):
        self.name = cfg.require("feeder.name")
        self._pf = cfg.require("powerflow.solver")
        self.s_base_mva = float(cfg.require("feeder.s_base_mva"))

        net = pn.case33bw()
        net.sn_mva = self.s_base_mva
        if list(net.bus.index) != list(range(len(net.bus))):
            raise RuntimeError("unexpected pandapower bus numbering")
        self.net = net

        n = len(net.bus)
        self.slack = int(net.ext_grid.bus.iloc[0])
        self.slack_vm = float(net.ext_grid.vm_pu.iloc[0])
        self.slack_va = float(np.deg2rad(net.ext_grid.va_degree.iloc[0]))
        self.nodes = [Node(str(pp_to_paper(b))) for b in net.bus.index]
        self.v_base_kv = net.bus.vn_kv.to_numpy(float)

        ties = {frozenset(map(paper_to_pp, t)) for t in cfg.require("feeder.tie_lines")}
        self.branches = [
            Branch(
                id=f"{pp_to_paper(ln.from_bus)}-{pp_to_paper(ln.to_bus)}",
                from_node=int(ln.from_bus),
                to_node=int(ln.to_bus),
                kind="line",
                in_service=bool(ln.in_service),
                is_tie=frozenset((int(ln.from_bus), int(ln.to_bus))) in ties,
            )
            for ln in net.line.itertuples()
        ]
        found = {frozenset((b.from_node, b.to_node)) for b in self.branches if b.is_tie}
        if found != ties:
            raise RuntimeError(f"tie lines missing from the model: {ties - found}")
        if any(b.in_service for b in self.branches if b.is_tie):
            raise RuntimeError("tie lines must be open in the base topology")

        # One load and one PV generator at every non-reference bus, so that solve()
        # only overwrites values.
        self._load_bus = net.load.bus.to_numpy(int)
        if sorted(self._load_bus) != [b for b in range(n) if b != self.slack]:
            raise RuntimeError("expected exactly one load at every non-reference bus")
        self.nominal_load_p = np.zeros(n)
        self.nominal_load_q = np.zeros(n)
        self.nominal_load_p[self._load_bus] = net.load.p_mw / self.s_base_mva
        self.nominal_load_q[self._load_bus] = net.load.q_mvar / self.s_base_mva
        for b in self._load_bus:
            pp.create_sgen(net, int(b), p_mw=0.0, q_mvar=0.0, name=f"PV {pp_to_paper(b)}")

        if not self.solve(self.nominal_load_p, self.nominal_load_q, np.zeros(n)).converged:
            raise RuntimeError("base power flow did not converge")
        self._ybus, self._yf = self._read_admittances()

    def _read_admittances(self) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        internal = self.net._ppc["internal"]
        order = self.net._pd2ppc_lookups["bus"][self.net.bus.index.to_numpy()]
        if internal["Ybus"].shape != (self.n_nodes, self.n_nodes):
            raise RuntimeError("pandapower merged or dropped buses")
        ybus = sp.csr_matrix(internal["Ybus"])[order][:, order]
        # internal Yf has one row per in-service branch, in line-table order.
        yf = sp.csr_matrix(internal["Yf"])[:, order]
        if yf.shape[0] != len(self.active_branches):
            raise RuntimeError("Yf rows do not match the in-service branches")
        for row, br in enumerate(self.active_branches):
            if set(yf[row].indices) != {br.from_node, br.to_node}:
                raise RuntimeError(f"Yf row {row} does not belong to branch {br.id}")
        return ybus, yf

    def solve(self, load_p, load_q, pv_p, start_taps=()) -> TrueState:
        if start_taps:
            raise ValueError("this feeder has no regulators")
        load_p, load_q, pv_p = self._check_inputs(load_p, load_q, pv_p)
        net, s = self.net, self.s_base_mva
        net.load["p_mw"] = load_p[self._load_bus] * s
        net.load["q_mvar"] = load_q[self._load_bus] * s
        net.sgen["p_mw"] = pv_p[self._load_bus] * s
        try:
            pp.runpp(net, **self._pf)
        except LoadflowNotConverged:
            nan_n = np.full(self.n_nodes, np.nan)
            nan_b = np.full(len(self.active_branches), np.nan)
            return TrueState(False, nan_n, nan_n, nan_n, nan_n, nan_b, nan_b, np.nan, np.nan)
        active = net.line.in_service.to_numpy(bool)
        line = net.res_line[active]
        return TrueState(
            converged=True,
            vm=net.res_bus.vm_pu.to_numpy(float).copy(),
            va=np.deg2rad(net.res_bus.va_degree.to_numpy(float)),
            # pandapower reports bus power as consumption; injection is its negative.
            p_inj=-net.res_bus.p_mw.to_numpy(float) / s,
            q_inj=-net.res_bus.q_mvar.to_numpy(float) / s,
            p_from=line.p_from_mw.to_numpy(float) / s,
            q_from=line.q_from_mvar.to_numpy(float) / s,
            p_loss=float(line.pl_mw.sum()) / s,
            q_loss=float(line.ql_mvar.sum()) / s,
        )

    def ybus(self, taps=()) -> sp.csr_matrix:
        return self._ybus.copy()

    def yf(self, taps=()) -> sp.csr_matrix:
        return self._yf.copy()
