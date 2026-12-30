"""Common feeder interface used by every later step.

Conventions
-----------
* All arrays are in p.u. and radians, ordered like ``nodes`` or ``active_branches``.
* Load arrays are ordered like ``load_ids``. On the 33-bus feeder these are the nodes. On
  the 123-bus feeder they are load objects, because a delta load spans two nodes and a
  constant-current or constant-impedance load draws its set power only at nominal voltage.
* A node is one bus (33-bus feeder) or one bus-phase pair (123-bus feeder).
* ``load_p``/``load_q`` are consumption (positive = load); ``pv_p`` is generation.
* Injection = generation - load, so a load is a NEGATIVE injection.
* ``Ybus @ V`` is the current injected at the nodes. ``Yf @ V`` is the current that
  enters each active branch conductor at its from-end.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass(frozen=True)
class Node:
    bus: str                 # bus name as used in the paper
    phase: int | None = None  # None for a single-phase-equivalent feeder

    @property
    def id(self) -> str:
        return self.bus if self.phase is None else f"{self.bus}.{self.phase}"


@dataclass(frozen=True)
class Branch:
    """One branch conductor. ``from_node``/``to_node`` index into ``nodes``."""

    id: str
    from_node: int
    to_node: int
    kind: str                # "line", "transformer", "regulator", ...
    in_service: bool
    is_tie: bool = False


@dataclass(frozen=True)
class TrueState:
    """Solver result. All arrays are NaN when ``converged`` is False."""

    converged: bool
    vm: np.ndarray           # |V| per node
    va: np.ndarray           # angle per node (rad)
    p_inj: np.ndarray        # net injection per node
    q_inj: np.ndarray
    p_from: np.ndarray       # flow into each active branch at its from-end
    q_from: np.ndarray
    p_loss: float            # total series losses
    q_loss: float
    taps: tuple[int, ...] = ()  # regulator tap positions, empty if none


class FeederModel(ABC):
    name: str
    nodes: list[Node]
    branches: list[Branch]        # all branches, including open tie lines
    slack: int                    # index of the reference node
    slack_vm: float               # fixed voltage at the reference node, p.u.
    slack_va: float               # rad
    s_base_mva: float
    v_base_kv: np.ndarray         # per node
    nominal_load_p: np.ndarray    # per entry of load_ids, p.u.
    nominal_load_q: np.ndarray

    @abstractmethod
    def solve(self, load_p: np.ndarray, load_q: np.ndarray, pv_p: np.ndarray,
              start_taps: tuple[int, ...] = ()) -> TrueState:
        """Run one power flow. Non-convergence is returned as a flag, not raised.

        Regulators start from ``start_taps`` (all neutral if empty) and move under their own
        control. The final positions are in ``TrueState.taps``, so a time series passes them on.
        """

    @abstractmethod
    def ybus(self, taps: tuple[int, ...] = ()) -> sp.csr_matrix:
        """Nodal admittance matrix (n_nodes x n_nodes), without loads or PV."""

    @abstractmethod
    def yf(self, taps: tuple[int, ...] = ()) -> sp.csr_matrix:
        """From-end branch admittances (n_active_branches x n_nodes)."""

    @property
    def load_ids(self) -> list[str]:
        return [n.id for n in self.nodes]

    @property
    def regulators(self) -> list[str]:
        """Names of the regulators, in the order of every tap tuple."""
        return []

    def start_voltage(self, taps: tuple[int, ...] = ()) -> tuple[np.ndarray, np.ndarray]:
        """(|V|, angle) to start an estimate from when there is no earlier one."""
        return np.ones(self.n_nodes), np.zeros(self.n_nodes)

    @property
    def load_nodes(self) -> list[int]:
        """Nodes with a load on them, in node order."""
        return [int(i) for i in np.flatnonzero((self.nominal_load_p != 0) | (self.nominal_load_q != 0))]

    def nodes_of_bus(self, bus) -> list[int]:
        """All phases of a bus."""
        out = [i for i, n in enumerate(self.nodes) if n.bus == str(bus)]
        if not out:
            raise KeyError(f"{self.name}: no bus {bus!r}")
        return out

    def branch_rows(self, name: str) -> list[int]:
        """Rows in active_branches of a branch, given its id or its id without the phase."""
        out = [k for k, b in enumerate(self.active_branches) if name in (b.id, b.id.rpartition(".")[0])]
        if not out:
            raise KeyError(f"{self.name}: no active branch {name!r}")
        return out

    @property
    def setting_columns(self) -> list[str]:
        """Column names of the network setting that selects Ybus: one tap per regulator, or the
        topology number on a feeder with a switching event. ``taps`` tuples follow this order."""
        return [f"tap:{r}" for r in self.regulators]

    def schedule(self, index: pd.DatetimeIndex) -> np.ndarray | None:
        """Setting of every step if it follows a timetable, None if regulators decide it."""
        return None

    def closed_branches(self, taps: tuple[int, ...] = ()) -> list[Branch]:
        """Branches that are closed at this setting. Differs from active_branches only with switching."""
        return self.active_branches

    @property
    def source_nodes(self) -> list[int]:
        """All phases of the reference bus. Only these nodes get power from the grid."""
        bus = self.nodes[self.slack].bus
        return [i for i, n in enumerate(self.nodes) if n.bus == bus]

    def requested_injections(self, load_p, load_q, pv_p, vm, va) -> np.ndarray:
        """Complex nodal injections that the load and PV inputs ask for at the given voltages.

        Leading time dimension on every argument. Written without the solver, to check it.
        """
        return np.asarray(pv_p) - np.asarray(load_p) - 1j * np.asarray(load_q)

    def nominal_node_load(self) -> np.ndarray:
        """Complex load per node at nominal set-points and unloaded voltages, p.u."""
        return self.nominal_load_p + 1j * self.nominal_load_q

    @property
    def load_buses(self) -> list[str]:
        """The bus of every entry of load_ids."""
        return [n.bus for n in self.nodes]

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def active_branches(self) -> list[Branch]:
        """Branches with a flow measurement row. With a switching event these are all branches that
        are closed at some time; the flow of one that is open at the moment is zero."""
        return [b for b in self.branches if b.in_service]

    def node_index(self, node_id: str | int) -> int:
        """Array index of a node, given its paper name (e.g. 18 or "18")."""
        for i, node in enumerate(self.nodes):
            if node.id == str(node_id):
                return i
        raise KeyError(f"{self.name}: no node {node_id!r}")

    def graph(self) -> nx.Graph:
        """Graph of the in-service network over node indices."""
        g = nx.Graph()
        g.add_nodes_from(range(self.n_nodes))
        g.add_edges_from((b.from_node, b.to_node) for b in self.active_branches)
        return g

    def _check_inputs(self, *arrays: np.ndarray) -> list[np.ndarray]:
        out = []
        for a in arrays:
            a = np.asarray(a, dtype=float)
            if a.shape != (self.n_nodes,):
                raise ValueError(f"expected shape ({self.n_nodes},), got {a.shape}")
            if not np.isfinite(a).all():
                raise ValueError("load/PV input contains NaN or infinity")
            if a[self.slack] != 0:
                raise ValueError("load or PV at the reference node is not supported")
            out.append(a)
        return out
