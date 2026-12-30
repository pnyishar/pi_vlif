"""Differentiable measurement function h(x).

State vector
    x = [angle of every non-reference node, |V| of every non-reference node]
With ``ref_vm_in_state=True`` the |V| part covers ALL nodes, in node order.
The reference angle is always fixed.

Measurements (p.u. and radians, injection = generation - load)
    v_mag, pmu_v_mag   |V| at a node
    pmu_angle          angle at a node
    p_inj, q_inj       S     = diag(V) conj(Ybus V)
    p_flow, q_flow     S_from = V_from conj(Yf V), at the branch from-end

Complex products are written out in real arithmetic so that the module works with
torch.func transforms and real-valued optimisers. Leading batch dimensions are kept.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from sim.feeders.base import FeederModel, TrueState

NODE_TYPES = ("v_mag", "pmu_v_mag", "pmu_angle", "p_inj", "q_inj")
BRANCH_TYPES = ("p_flow", "q_flow")


@dataclass(frozen=True)
class Measurement:
    type: str
    index: int  # node index, or active-branch index for flows


class MeasurementFunction(nn.Module):
    def __init__(
        self,
        ybus,
        yf,
        from_nodes: Sequence[int],
        ref_nodes: int | Sequence[int],
        ref_vm: float | Sequence[float],
        ref_va: float | Sequence[float],
        measurements: Sequence[Measurement],
        ref_vm_in_state: bool,
        dtype: torch.dtype = torch.float64,
    ):
        super().__init__()
        ybus = np.asarray(ybus.toarray() if hasattr(ybus, "toarray") else ybus)
        yf = np.asarray(yf.toarray() if hasattr(yf, "toarray") else yf)
        n, b = ybus.shape[0], yf.shape[0]
        if ybus.shape != (n, n) or yf.shape != (b, n) or len(from_nodes) != b:
            raise ValueError("inconsistent Ybus, Yf and from_nodes shapes")
        self.n_nodes, self.n_branches = n, b
        self.ref_vm_in_state = bool(ref_vm_in_state)
        self.measurements = list(measurements)

        ref = np.atleast_1d(np.asarray(ref_nodes, dtype=int))
        non_ref = np.setdiff1d(np.arange(n), ref)
        va0, vm0 = np.zeros(n), np.zeros(n)
        va0[ref], vm0[ref] = ref_va, ref_vm

        def real(name, value):
            self.register_buffer(name, torch.as_tensor(np.array(value), dtype=dtype))

        def index(name, value):
            self.register_buffer(name, torch.as_tensor(np.array(value), dtype=torch.long))

        real("_g", ybus.real)
        real("_b", ybus.imag)
        real("_gf", yf.real)
        real("_bf", yf.imag)
        real("_va_fixed", va0)
        real("_vm_fixed", np.zeros(n) if ref_vm_in_state else vm0)
        index("_from", list(from_nodes))
        index("_va_nodes", non_ref)
        index("_vm_nodes", np.arange(n) if ref_vm_in_state else non_ref)

        # Offsets of each quantity in the concatenated vector built by forward().
        offset = {"v_mag": 0, "pmu_v_mag": 0, "pmu_angle": n, "p_inj": 2 * n,
                  "q_inj": 3 * n, "p_flow": 4 * n, "q_flow": 4 * n + b}
        select = []
        for m in self.measurements:
            size = n if m.type in NODE_TYPES else b
            if m.type not in offset:
                raise ValueError(f"unknown measurement type {m.type!r}")
            if not 0 <= m.index < size:
                raise ValueError(f"index out of range: {m}")
            select.append(offset[m.type] + m.index)
        index("_select", select)
        self._closed_form = None  # filled on first use of jacobian_numpy

    @classmethod
    def from_feeder(cls, feeder: FeederModel, measurements, ref_vm_in_state: bool,
                    taps: tuple[int, ...] = (), dtype: torch.dtype = torch.float64):
        return cls(
            feeder.ybus(taps), feeder.yf(taps),
            [br.from_node for br in feeder.active_branches],
            feeder.slack, feeder.slack_vm, feeder.slack_va,
            measurements, ref_vm_in_state, dtype,
        )

    @property
    def n_states(self) -> int:
        return len(self._va_nodes) + len(self._vm_nodes)

    @property
    def n_measurements(self) -> int:
        return len(self.measurements)

    def pack_state(self, vm, va) -> Tensor:
        """(|V|, angle) at all nodes -> x. The reference values are dropped."""
        vm = torch.as_tensor(vm, dtype=self._g.dtype, device=self._g.device)
        va = torch.as_tensor(va, dtype=self._g.dtype, device=self._g.device)
        return torch.cat([va[..., self._va_nodes], vm[..., self._vm_nodes]], dim=-1)

    def unpack_state(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """x -> (|V|, angle) at all nodes, with the reference values filled in."""
        if x.shape[-1] != self.n_states:
            raise ValueError(f"expected {self.n_states} states, got {x.shape[-1]}")
        k = len(self._va_nodes)
        base = x.new_zeros(x.shape[:-1] + (self.n_nodes,))
        va = (base + self._va_fixed).index_copy(-1, self._va_nodes, x[..., :k])
        vm = (base + self._vm_fixed).index_copy(-1, self._vm_nodes, x[..., k:])
        return vm, va

    def forward(self, x: Tensor) -> Tensor:
        vm, va = self.unpack_state(x)
        e, f = vm * torch.cos(va), vm * torch.sin(va)

        def current(g, b):  # (g + jb)(e + jf)
            return e @ g.T - f @ b.T, f @ g.T + e @ b.T

        ir, ii = current(self._g, self._b)
        fr, fi = current(self._gf, self._bf)
        ef, ff = e[..., self._from], f[..., self._from]
        everything = torch.cat(
            [vm, va,
             e * ir + f * ii, f * ir - e * ii,          # V conj(I)
             ef * fr + ff * fi, ff * fr - ef * fi],
            dim=-1,
        )
        return everything[..., self._select]

    def jacobian(self, x: Tensor) -> Tensor:
        """dh/dx by automatic differentiation, shape (..., m, n)."""
        jac = torch.func.jacfwd(self.forward)
        for _ in range(x.dim() - 1):
            jac = torch.func.vmap(jac)
        return jac(x)


    def jacobian_numpy(self, x: np.ndarray) -> np.ndarray:
        """The same dh/dx for one state from the closed-form derivatives. Much faster, no autograd.

        With S_i = V_i conj(I_i) and I = Y V:
            dS_i/dva_k = -j V_i conj(Y_ik V_k) + [i = k] j S_i
            dS_i/dvm_k =    V_i conj(Y_ik V_k) / |V_k| + [i = k] S_i / |V_i|
        """
        if self._closed_form is None:
            self._closed_form = self._prepare_closed_form()
        parts, direct = self._closed_form
        n = self.n_nodes
        vm, va = (t.numpy() for t in self.unpack_state(torch.from_numpy(np.asarray(x, dtype=float))))
        v = vm * np.exp(1j * va)
        jac = np.zeros((self.n_measurements, 2 * n))
        for y, at, (p_rows, p_out), (q_rows, q_out) in parts:
            t = v[at, None] * np.conj(y * v)
            s = t.sum(axis=1)
            d_va, d_vm = -1j * t, t / vm
            k = np.arange(len(at))
            d_va[k, at] += 1j * s
            d_vm[k, at] += s / vm[at]
            jac[p_out, :n], jac[p_out, n:] = d_va.real[p_rows], d_vm.real[p_rows]
            jac[q_out, :n], jac[q_out, n:] = d_va.imag[q_rows], d_vm.imag[q_rows]
        jac[direct] = 1.0
        return jac[:, np.concatenate([self._va_nodes.numpy(), n + self._vm_nodes.numpy()])]

    def _prepare_closed_form(self):
        """Only the metered rows of Ybus and Yf, and where their values go in the output."""
        parts = []
        start = self._from.numpy()
        for g, b, p_type, q_type in ((self._g, self._b, "p_inj", "q_inj"), (self._gf, self._bf, "p_flow", "q_flow")):
            used = sorted({m.index for m in self.measurements if m.type in (p_type, q_type)})
            if not used:
                continue
            place = {i: r for r, i in enumerate(used)}

            def rows(kind):
                hit = [(place[m.index], k) for k, m in enumerate(self.measurements) if m.type == kind]
                return tuple(np.array(hit, dtype=int).reshape(-1, 2).T)

            y = (g.double().numpy() + 1j * b.double().numpy())[used]
            at = np.array(used) if p_type == "p_inj" else start[used]
            parts.append((y, at, rows(p_type), rows(q_type)))
        direct = [(k, m.index + (0 if m.type == "pmu_angle" else self.n_nodes))
                  for k, m in enumerate(self.measurements) if m.type in ("v_mag", "pmu_v_mag", "pmu_angle")]
        return parts, tuple(np.array(direct, dtype=int).reshape(-1, 2).T)


def all_candidates(feeder: FeederModel) -> list[Measurement]:
    """Every measurable quantity: all node quantities, all flows, and the PMU on every phase of the reference bus."""
    nodes, branches = range(feeder.n_nodes), range(len(feeder.active_branches))
    out = [Measurement(t, i) for t in ("v_mag", "p_inj", "q_inj") for i in nodes]
    out += [Measurement(t, i) for t in BRANCH_TYPES for i in branches]
    head = [i for i in nodes if feeder.nodes[i].bus == feeder.nodes[feeder.slack].bus]
    return out + [Measurement(t, i) for t in ("pmu_v_mag", "pmu_angle") for i in head]


def measurement_id(feeder: FeederModel, m: Measurement) -> str:
    """Column name used in all files, e.g. "v_mag:18" or "p_flow:1-2"."""
    where = feeder.nodes[m.index].id if m.type in NODE_TYPES else feeder.active_branches[m.index].id
    return f"{m.type}:{where}"


def solver_values(state: TrueState, measurements: Sequence[Measurement]) -> np.ndarray:
    """The same quantities as reported by the power-flow solver, not by h(x)."""
    source = {"v_mag": state.vm, "pmu_v_mag": state.vm, "pmu_angle": state.va,
              "p_inj": state.p_inj, "q_inj": state.q_inj,
              "p_flow": state.p_from, "q_flow": state.q_from}
    return np.array([source[m.type][m.index] for m in measurements])
