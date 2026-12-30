"""IEEE 123-bus feeder on OpenDSS.

* A node is one bus phase, such as "47.2". Its voltage base is the bus's line-to-neutral kV
  and its power base is the common ``s_base_mva``.
* Ybus and Yf are assembled from the primitive matrices of lines, transformers, regulators
  and capacitors only. Loads, PV and the source never enter them.
* All angles are relative to the reference node, because the source has a small impedance
  and bus 150 is therefore not at exactly zero degrees.
* Bus 610 and its transformer are left out (``omitted_transformers``): no load is connected
  there, and the delta-delta bank leaves its voltage to ground undetermined.
* OpenDSS holds one circuit per process, so use one feeder object per process.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import opendssdirect as dss
import scipy.sparse as sp
import scipy.sparse.linalg  # noqa: F401  (sp.linalg)

from sim.config import REPO_ROOT, Config
from sim.feeders.base import Branch, FeederModel, Node, TrueState

_WINDING = 2  # every regulator acts on winding 2
_EXPONENT = {1: 0, 2: 2, 5: 1}  # OpenDSS load model -> power follows |V|^exponent
_WHOLE_MATRIX = 2  # BuildYMatrix option; 1 leaves out shunts, 0 does nothing


class IEEE123Feeder(FeederModel):
    def __init__(self, cfg: Config):
        self.name = cfg.require("feeder.name")
        self.s_base_mva = float(cfg.require("feeder.s_base_mva"))
        control = cfg.require("feeder.regulator_control")
        solver = cfg.require("powerflow.solver")
        path = REPO_ROOT / cfg.require("feeder.master_dss")
        if not path.is_file():
            raise FileNotFoundError(f"put the official OpenDSS files in {path.parent}")

        dss.Basic.AllowChangeDir(False)
        self._run(f'Compile "{path}"')
        self._opened = cfg.require("feeder.open_switches")
        for sw in self._opened:
            self._run(f"Line.{sw['line']}.enabled=no")
        known = {t.lower() for t in dss.Transformers.AllNames()}
        for name in cfg.require("feeder.omitted_transformers"):
            if name.lower() not in known:
                raise RuntimeError(f"no transformer {name!r} to leave out")
            self._run(f"Transformer.{name}.enabled=no")
        self._regulators = list(dss.RegControls.AllNames())
        if set(self._regulators) != set(control["delay_seconds"]):
            raise RuntimeError(f"unexpected regulators: {self._regulators}")
        self._reg_transformer = []
        for reg in self._regulators:
            self._run(f"RegControl.{reg}.maxtapchange={control['maxtapchange']}")
            self._run(f"RegControl.{reg}.delay={control['delay_seconds'][reg]}")
            dss.RegControls.Name(reg)
            if dss.RegControls.TapWinding() != _WINDING:
                raise RuntimeError(f"{reg} does not act on winding {_WINDING}")
            self._reg_transformer.append(dss.RegControls.Transformer())
        self._run(f"Set tolerance={solver['tolerance']}")
        self._run(f"Set maxiterations={solver['max_iterations']}")
        self._run(f"Set maxcontroliter={solver['max_control_iterations']}")
        self._run("Set controlmode=static")

        self._loads = list(dss.Loads.AllNames())
        self._load_model: list[tuple] = []  # voltage exponent, delta, phases, kV, (Vlowpu, Vminpu, Vmaxpu)
        self._pv: dict[int, str] = {}
        p, q = [], []
        for name in self._loads:
            dss.Loads.Name(name)
            p.append(dss.Loads.kW())
            q.append(dss.Loads.kvar())
            self._load_model.append((_EXPONENT[dss.Loads.Model()], bool(dss.Loads.IsDelta()),
                                     dss.Loads.Phases(), dss.Loads.kV(),
                                     (self._property("Vlowpu"), dss.Loads.Vminpu(), dss.Loads.Vmaxpu())))
        self.nominal_load_p = np.array(p) / (self.s_base_mva * 1e3)
        self.nominal_load_q = np.array(q) / (self.s_base_mva * 1e3)

        self._run("Solve")
        names = [n.lower() for n in dss.Circuit.YNodeOrder()]
        self.nodes = [Node(bus, int(phase)) for bus, phase in (n.split(".") for n in names)]
        self._index = {n.id: i for i, n in enumerate(self.nodes)}
        base = []
        for node in self.nodes:
            dss.Circuit.SetActiveBus(node.bus)
            base.append(dss.Bus.kVBase())  # line-to-neutral
        self.v_base_kv = np.array(base)
        self.slack = self.node_index(cfg.require("feeder.reference_node"))
        self.slack_va = 0.0
        dss.Vsources.First()
        self.slack_vm = float(dss.Vsources.PU())

        self._elements = self._delivery_elements()
        self.branches = self._list_branches()
        self._y_cache: dict[tuple[int, ...], tuple[sp.csr_matrix, sp.csr_matrix]] = {}
        # Each load's nodes, to turn element powers into nodal injections.
        self._load_nodes = [self._terminal_nodes(f"Load.{n}") for n in self._loads]
        self._source_terminal = self._terminal_nodes(f"Vsource.{dss.Vsources.Name()}")

    # ---- OpenDSS helpers -----------------------------------------------------
    @staticmethod
    def _run(command: str) -> None:
        dss.Text.Command(command)
        if dss.Error.Number():
            raise RuntimeError(f"OpenDSS: {command!r}: {dss.Error.Description()}")

    @staticmethod
    def _property(name: str) -> float:
        """A numeric property of the active element that has no function of its own."""
        return float(dss.Properties.Value(name))

    def node_index(self, node_id) -> int:
        try:
            return self._index[str(node_id).lower()]
        except KeyError:
            raise KeyError(f"{self.name}: no node {node_id!r}") from None

    def _terminal_nodes(self, element: str) -> list[int]:
        """Node index of every conductor, terminal by terminal; -1 for ground."""
        dss.Circuit.SetActiveElement(element)
        n_cond = dss.CktElement.NumConductors()
        phases = dss.CktElement.NodeOrder()
        out = []
        for t, bus in enumerate(dss.CktElement.BusNames()):
            bus = bus.split(".")[0].lower()
            for ph in phases[t * n_cond : (t + 1) * n_cond]:
                out.append(-1 if ph == 0 else self._index[f"{bus}.{ph}"])
        return out

    def _delivery_elements(self) -> list[dict]:
        """Enabled lines, transformers and capacitors with their nodes."""
        regs = {t.lower() for t in self._reg_transformer}
        out = []
        for full in dss.Circuit.AllElementNames():
            kind, name = full.split(".", 1)
            kind = kind.lower()
            if kind in ("load", "vsource", "generator", "regcontrol"):
                continue
            if kind not in ("line", "transformer", "capacitor"):
                raise RuntimeError(f"unexpected element {full}")
            dss.Circuit.SetActiveElement(full)
            if not dss.CktElement.Enabled():
                continue
            out.append({"full": full, "name": name, "n_cond": dss.CktElement.NumConductors(),
                        "kind": "regulator" if name.lower() in regs else kind,
                        "nodes": self._terminal_nodes(full)})
        return out

    def _list_branches(self) -> list[Branch]:
        out = []
        for e in self._elements:
            if e["kind"] == "capacitor":
                continue
            for a, b in self._conductors(e):
                out.append(Branch(f"{e['name']}.{self.nodes[a].phase}", a, b, e["kind"], True))
        for sw in self._opened:
            phases = {n.phase for n in self.nodes if n.bus == sw["from"]} & {n.phase for n in self.nodes if n.bus == sw["to"]}
            out += [Branch(f"{sw['line'].lower()}.{k}", self.node_index(f"{sw['from']}.{k}"),
                           self.node_index(f"{sw['to']}.{k}"), "line", False, True) for k in sorted(phases)]
        return out

    @staticmethod
    def _conductors(e: dict) -> list[tuple[int, int]]:
        """(from, to) node pairs of an element's phase conductors, grounded ones left out."""
        k = e["n_cond"]
        return [(a, b) for a, b in zip(e["nodes"][:k], e["nodes"][k : 2 * k]) if a >= 0 and b >= 0]

    # ---- power flow ----------------------------------------------------------
    @property
    def load_ids(self) -> list[str]:
        return list(self._loads)

    @property
    def load_nodes(self) -> list[int]:
        return sorted({i for nodes in self._load_nodes for i in nodes if i >= 0})

    @property
    def load_buses(self) -> list[str]:
        return [next(self.nodes[i].bus for i in nodes if i >= 0) for nodes in self._load_nodes]

    @property
    def regulators(self) -> list[str]:
        return list(self._regulators)

    def requested_injections(self, load_p, load_q, pv_p, vm, va) -> np.ndarray:
        """Follows the OpenDSS load rules. A load keeps its voltage model between its own Vminpu
        and Vmaxpu. Above, it is a constant impedance. Below, its current falls linearly to that
        of its rated impedance at Vlowpu. Lower voltages than Vlowpu are not covered."""
        v = np.asarray(vm) * np.exp(1j * np.asarray(va))
        s = np.array(pv_p, dtype=complex)
        load = np.asarray(load_p) + 1j * np.asarray(load_q)
        for k, (nodes, (exponent, delta, phases, kv, limits)) in enumerate(zip(self._load_nodes, self._load_model)):
            if delta and phases != 1:
                raise NotImplementedError("three-phase delta load")
            rated_kv = kv if phases == 1 else kv / np.sqrt(3)
            for a in nodes[:phases]:
                b = nodes[1] if delta else -1
                v_b = v[..., b] if delta else 0.0
                across = v[..., a] - v_b
                pu = np.abs(across) * self.v_base_kv[a] / rated_kv
                low, vmin, vmax = limits
                amps = np.minimum(pu, vmax) ** (exponent - 1) * np.maximum(pu / vmax, 1.0)
                sag = low + (vmin ** (exponent - 1) - low) * (pu - low) / (vmin - low)
                power = load[..., k] / phases * pu * np.where(pu < vmin, sag, amps)
                current = np.conj(power / across)
                s[..., a] -= v[..., a] * np.conj(current)
                if delta:
                    s[..., b] += v_b * np.conj(current)
        return s

    def nominal_node_load(self) -> np.ndarray:
        """A load between two phases draws from both, with a different P and Q at each."""
        vm, va = self.start_voltage()
        return -self.requested_injections(self.nominal_load_p, self.nominal_load_q, np.zeros(self.n_nodes), vm, va)

    def _set_taps(self, taps: tuple[int, ...]) -> None:
        for reg, tap in zip(self._regulators, taps):
            dss.RegControls.Name(reg)
            dss.RegControls.TapNumber(int(tap))

    def _get_taps(self) -> tuple[int, ...]:
        out = []
        for reg in self._regulators:
            dss.RegControls.Name(reg)
            out.append(int(dss.RegControls.TapNumber()))
        return tuple(out)

    def _checked_taps(self, taps) -> tuple[int, ...]:
        taps = tuple(int(t) for t in taps) or (0,) * len(self._regulators)
        if len(taps) != len(self._regulators):
            raise ValueError(f"expected {len(self._regulators)} tap positions, got {len(taps)}")
        return taps

    def _set_pv(self, pv_p: np.ndarray) -> None:
        for i in np.flatnonzero(pv_p):
            if int(i) not in self._pv:
                node = self.nodes[i]
                name = f"pv_{node.bus}_{node.phase}"
                self._run(f"New Generator.{name} phases=1 bus1={node.id} kV={self.v_base_kv[i]} "
                          f"kW=0 kvar=0 model=1 vminpu=0.5 vmaxpu=1.5")
                self._pv[int(i)] = name
        for i, name in self._pv.items():
            self._run(f"Generator.{name}.kW={float(pv_p[i]) * self.s_base_mva * 1e3!r}")
            self._run(f"Generator.{name}.kvar=0")

    def solve(self, load_p, load_q, pv_p, start_taps=(), hold_taps: bool = False) -> TrueState:
        """``hold_taps=True`` keeps the regulators at ``start_taps``."""
        load_p, load_q, pv_p = (np.asarray(a, dtype=float) for a in (load_p, load_q, pv_p))
        if load_p.shape != (len(self._loads),) or load_q.shape != load_p.shape or pv_p.shape != (self.n_nodes,):
            raise ValueError("wrong input shape: loads follow load_ids, PV follows nodes")
        if not all(np.isfinite(a).all() for a in (load_p, load_q, pv_p)):
            raise ValueError("load/PV input contains NaN or infinity")
        kva = self.s_base_mva * 1e3
        for name, p, q in zip(self._loads, load_p, load_q):
            dss.Loads.Name(name)
            dss.Loads.kW(p * kva)
            dss.Loads.kvar(q * kva)
        self._set_pv(pv_p)
        self._set_taps(self._checked_taps(start_taps))
        self._run(f"Set controlmode={'off' if hold_taps else 'static'}")
        dss.Solution.Solve()
        if dss.Error.Number() or not dss.Solution.Converged() or not dss.Solution.ControlActionsDone():
            nan_n, nan_b = np.full(self.n_nodes, np.nan), np.full(len(self.active_branches), np.nan)
            return TrueState(False, nan_n, nan_n, nan_n, nan_n, nan_b, nan_b, np.nan, np.nan, self._get_taps())

        raw = np.asarray(dss.Circuit.YNodeVArray())
        v = (raw[::2] + 1j * raw[1::2]) / (self.v_base_kv * 1e3)
        v = v * np.exp(-1j * np.angle(v[self.slack]))
        s = self._injections()
        flow = self._branch_flows()
        loss = s.sum()
        return TrueState(True, np.abs(v), np.angle(v), s.real, s.imag, flow.real, flow.imag,
                         float(loss.real), float(loss.imag), self._get_taps())

    def _powers(self) -> np.ndarray:
        """Power into each conductor of the active element, p.u."""
        p = np.asarray(dss.CktElement.Powers())
        return (p[::2] + 1j * p[1::2]) / (self.s_base_mva * 1e3)

    def _injections(self) -> np.ndarray:
        """Net injection per node, summed from the source, load and PV elements themselves."""
        s = np.zeros(self.n_nodes, dtype=complex)
        elements = [(f"Load.{n}", k) for n, k in zip(self._loads, self._load_nodes)]
        elements += [(f"Generator.{n}", [i, -1]) for i, n in self._pv.items()]
        elements.append((f"Vsource.{dss.Vsources.Name()}", self._source_terminal))
        for full, nodes in elements:
            dss.Circuit.SetActiveElement(full)
            for i, power in zip(nodes, self._powers()):
                if i >= 0:
                    s[i] -= power
        return s

    def _branch_flows(self) -> np.ndarray:
        out = []
        for e in self._elements:
            if e["kind"] == "capacitor":
                continue
            dss.Circuit.SetActiveElement(e["full"])
            k = e["n_cond"]
            power = self._powers()
            out += [power[c] for c in range(k) if e["nodes"][c] >= 0 and e["nodes"][k + c] >= 0]
        return np.array(out)

    # ---- admittances ---------------------------------------------------------
    def _admittances(self, taps) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        taps = self._checked_taps(taps)
        if taps not in self._y_cache:
            before = self._get_taps()
            self._set_taps(taps)
            dss.Solution.BuildYMatrix(_WHOLE_MATRIX, 0)
            self._y_cache[taps] = self._assemble()
            self._set_taps(before)
            dss.Solution.BuildYMatrix(_WHOLE_MATRIX, 0)
        return self._y_cache[taps]

    def _assemble(self) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        volts = self.v_base_kv * 1e3
        y = sp.lil_matrix((self.n_nodes, self.n_nodes), dtype=complex)
        rows = []
        for e in self._elements:
            dss.Circuit.SetActiveElement(e["full"])
            raw = np.asarray(dss.CktElement.YPrim())
            nodes = np.array(e["nodes"])
            yp = (raw[::2] + 1j * raw[1::2]).reshape(len(nodes), len(nodes), order="F")
            keep = np.flatnonzero(nodes >= 0)
            at = nodes[keep]
            block = yp[np.ix_(keep, keep)] * np.outer(volts[at], volts[at]) / (self.s_base_mva * 1e6)
            for a, i in enumerate(at):
                for b, j in enumerate(at):
                    y[i, j] += block[a, b]
            if e["kind"] != "capacitor":
                k = e["n_cond"]
                position = {c: a for a, c in enumerate(keep)}
                for c in range(k):
                    if nodes[c] >= 0 and nodes[k + c] >= 0:
                        row = np.zeros(self.n_nodes, dtype=complex)
                        np.add.at(row, at, block[position[c]])
                        rows.append(row)
        return y.tocsr(), sp.csr_matrix(np.array(rows))

    def ybus(self, taps=()) -> sp.csr_matrix:
        return self._admittances(taps)[0].copy()

    def yf(self, taps=()) -> sp.csr_matrix:
        return self._admittances(taps)[1].copy()

    def start_voltage(self, taps=()) -> tuple[np.ndarray, np.ndarray]:
        """Voltages of the unloaded feeder: right phase angles and regulator ratios."""
        y = self._admittances(taps)[0].tocsc()
        head = self.source_nodes
        rest = np.setdiff1d(np.arange(self.n_nodes), head)
        v = np.zeros(self.n_nodes, dtype=complex)
        v[head] = [self.slack_vm * np.exp(-2j * np.pi / 3 * (self.nodes[i].phase - self.nodes[self.slack].phase))
                   for i in head]
        v[rest] = sp.linalg.spsolve(y[rest][:, rest], -y[rest][:, head] @ v[head])
        return np.abs(v), np.angle(v)

    # ---- topology ------------------------------------------------------------
    def bus_phases(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for n in self.nodes:
            out.setdefault(n.bus, []).append(n.phase)
        return {b: sorted(p) for b, p in out.items()}

    def bus_edges(self) -> set[tuple[str, str]]:
        """In-service connections between buses, one per element or bank."""
        return {(self.nodes[b.from_node].bus, self.nodes[b.to_node].bus) for b in self.active_branches}

    def distance_order(self) -> list[str]:
        """Buses in breadth-first order from the reference bus."""
        near: dict[str, set[str]] = {}
        for a, b in self.bus_edges():
            near.setdefault(a, set()).add(b)
            near.setdefault(b, set()).add(a)
        start = self.nodes[self.slack].bus
        seen, queue = [start], deque([start])
        while queue:
            for nxt in sorted(near[queue.popleft()] - set(seen)):
                seen.append(nxt)
                queue.append(nxt)
        return seen
