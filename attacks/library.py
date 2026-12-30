"""Attack scenarios S1-S5 and their ground-truth labels.

S1 scales random meters. S2-S5 are stealthy AC attacks built from false loads:
    1. choose target buses and a believable false load change per time step;
    2. solve the power-flow equations from the attacker's estimate x_hat with the
       false loads, which gives the shifted state x_hat + c;
    3. inject a = h(x_hat + c) - h(x_hat).
The voltages and angles at the reference bus stay at their estimated values, so the PMU
is never touched. Taps stay as they are: a false reading does not move a real regulator.
Targets are buses; every loaded phase of a target bus changes by the same fraction.
Virtual measurements are not meters, so nobody can falsify them. An attacked step has at least one compromised measurement.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse.linalg as spla
import torch

from sim.config import Config
from sim.feeders.base import FeederModel
from sim.measurement.hx import NODE_TYPES, Measurement, MeasurementFunction
from sim.measurement.placement import Sensor

SCENARIOS = ("s1", "s2", "s3", "s4", "s5")


class AttackError(RuntimeError):
    pass


@dataclass
class Episode:
    scenario: str
    start: int                 # row in the attacker's data
    stage: np.ndarray          # planned stage per step
    a: np.ndarray              # injected values, steps x measurements
    c: np.ndarray | None       # state shift, steps x states (None for S1)
    targets: list[np.ndarray]  # target node indices per step (S1: node of each attacked meter)
    info: dict = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.a)


@dataclass
class Plan:
    """False active load per step and node, in p.u., before any physics."""

    d_load: np.ndarray
    stage: np.ndarray
    info: dict


class AttackLibrary:
    def __init__(self, feeder: FeederModel, sensors: list[Sensor], h: MeasurementFunction,
                 peak_load: np.ndarray, cfg: Config, attack_cfg: Config,
                 h_at: Callable[[tuple], MeasurementFunction] | None = None, taps: np.ndarray | None = None):
        """``peak_load``: peak net active load per node over the training months, p.u.

        On a feeder with regulators, ``h_at`` gives h(x) for a tap configuration and ``taps``
        has the taps of every row of the data passed to ``make``. ``h`` is then used only for
        what does not depend on taps.
        """
        self.feeder, self.sensors, self.h = feeder, sensors, h
        self.c = attack_cfg
        self.common = attack_cfg.require("common")
        self.stage_code = attack_cfg.require("labels.stage")
        self.peak = np.asarray(peak_load, dtype=float)
        self.h_at = h_at or (lambda t: h)
        self.taps = taps
        solver = cfg.to_dict().get("attack", {"power_flow": "newton"})
        if solver["power_flow"] not in ("newton", "fixed_point"):
            raise ValueError(f"unknown power flow {solver['power_flow']!r}")
        self.fixed_point = solver if solver["power_flow"] == "fixed_point" else None
        self._factorised: dict[tuple, tuple] = {}
        # A target bus is represented by its first loaded node.
        self.nodes_at: dict[int, list[int]] = {}
        first: dict[str, int] = {}
        for i in feeder.load_nodes:
            self.nodes_at.setdefault(first.setdefault(feeder.nodes[i].bus, i), []).append(i)
        self.load_nodes = np.array(sorted(self.nodes_at))
        self._first_node = first
        self._graphs: dict[tuple, nx.Graph] = {}
        self.graph = self._graph_at(())
        has_pv = cfg.require("profiles.pv_penetration") > 0
        pv = {i for b in cfg.require("profiles.pv_buses") for i in feeder.nodes_of_bus(b)} if has_pv else set()
        self.no_pv = np.array([i not in pv for i in range(feeder.n_nodes)])
        with np.errstate(divide="ignore", invalid="ignore"):
            nominal = feeder.nominal_node_load()
            self.q_per_p = np.where(nominal.real > 0, nominal.imag / nominal.real, 0.0)
        self.pmu = np.array([s.device == "pmu" for s in sensors])
        self.virtual = np.array([s.device == "virtual" for s in sensors])
        # S1 scales readings, so it skips those that are always 0 at PV meters without load: the
        # reactive power (unity power factor), and the active power too if no PV is installed.
        always_zero = ("q_inj",) if has_pv else ("p_inj", "q_inj")
        idle = np.array([s.measurement.type in always_zero and s.measurement.index not in feeder.load_nodes
                         for s in sensors])
        self.meters = np.flatnonzero(~(self.pmu | self.virtual | idle))
        self.sensor_node = np.array([
            s.measurement.index if s.measurement.type in NODE_TYPES
            else feeder.active_branches[s.measurement.index].from_node for s in sensors])

        # Square system for the attacker's power flow: P and Q at every other node,
        # with the voltage at the reference bus held at its estimate.
        others = [i for i in range(feeder.n_nodes) if i not in feeder.source_nodes]
        rows = [Measurement(t, i) for t in ("p_inj", "q_inj") for i in others]
        if h.ref_vm_in_state:
            rows.append(Measurement("v_mag", feeder.slack))
        self._others = np.array(others)
        self._pf = None if self.fixed_point else MeasurementFunction.from_feeder(feeder, rows, h.ref_vm_in_state)

    def _graph_at(self, taps: tuple) -> nx.Graph:
        """Neighbouring load buses at this network setting. Only switching changes them."""
        closed = self.feeder.closed_branches(taps)
        key = tuple(b.id for b in closed)
        if key not in self._graphs:
            self._graphs[key] = self._load_bus_graph(self._first_node, closed)
        return self._graphs[key]

    def _load_bus_graph(self, first: dict[str, int], closed) -> nx.Graph:
        """Load buses as nodes; joined if no other load bus lies between them."""
        f = self.feeder
        buses = nx.Graph([(f.nodes[b.from_node].bus, f.nodes[b.to_node].bus) for b in closed])
        buses.remove_node(f.nodes[f.slack].bus)
        out = nx.Graph()
        out.add_nodes_from(first.values())
        for bus, i in first.items():
            seen, stack = {bus}, [bus]
            while stack:
                for nxt in buses.neighbors(stack.pop()):
                    if nxt in seen:
                        continue
                    seen.add(nxt)
                    if nxt in first:
                        out.add_edge(i, first[nxt])
                    else:
                        stack.append(nxt)
        return out

    # ---- physics -------------------------------------------------------------
    @staticmethod
    def _by_taps(taps: np.ndarray) -> dict[tuple, np.ndarray]:
        """Row numbers of each tap configuration."""
        groups: dict[tuple, list[int]] = {}
        for k, t in enumerate(taps):
            groups.setdefault(tuple(int(v) for v in t), []).append(k)
        return {t: np.array(rows) for t, rows in groups.items()}

    def _taps_of(self, start: int, stop: int, n_rows: int) -> np.ndarray:
        if self.taps is None:
            if self.feeder.setting_columns:
                raise AttackError("the library needs the taps of this feeder")
            return np.empty((stop - start, 0), dtype=int)
        if len(self.taps) != n_rows:
            raise AttackError("the taps do not belong to these readings")
        return self.taps[start:stop]

    def _phasors(self, x: np.ndarray) -> np.ndarray:
        vm, va = (t.numpy() for t in self.h.unpack_state(torch.from_numpy(x)))
        return vm * np.exp(1j * va)

    def _fixed_point_state(self, x_hat: np.ndarray, d_load: np.ndarray, taps: np.ndarray) -> np.ndarray:
        """dV = Y^-1 dI, repeated until the currents match the false loads. Working with the
        change dV instead of V keeps rounding small next to the near-zero impedances."""
        others, x = self._others, x_hat.copy()
        active = np.flatnonzero(d_load.any(axis=1))
        for t, at in self._by_taps(taps[active]).items():
            if t not in self._factorised:
                y = self.feeder.ybus(t).tocsc()
                self._factorised[t] = y, spla.splu(y[others][:, others].tocsc())
            y, lu = self._factorised[t]
            rows = active[at]
            v0 = self._phasors(x_hat[rows])
            i0 = (y @ v0.T).T[:, others]
            v0o, false = v0[:, others], (d_load * (1 + 1j * self.q_per_p))[rows][:, others]
            goal, dv = v0o * np.conj(i0) - false, np.zeros_like(v0o)
            for _ in range(self.fixed_point["max_iterations"]):
                # conj(goal / v) - i0, written so that untouched nodes start at exactly zero
                di = -np.conj((false + dv * np.conj(i0)) / (v0o + dv))
                new = lu.solve(di.T).T
                change, dv = np.abs(new - dv).max(), new
                if not np.isfinite(change) or change < self.fixed_point["tolerance"]:
                    break
            if not change < self.fixed_point["tolerance"]:
                raise AttackError("the attacker's power flow did not converge")
            vm, va = (a.numpy().copy() for a in self.h.unpack_state(torch.from_numpy(x_hat[rows])))
            vm[:, others], va[:, others] = np.abs(v0o + dv), va[:, others] + np.angle(1 + dv / v0o)
            x[rows] = self.h.pack_state(vm, va).numpy()
        return x

    def shifted_state(self, x_hat: np.ndarray, d_load: np.ndarray, taps: np.ndarray | None = None) -> np.ndarray:
        """x_hat + c for false loads d_load (steps x nodes)."""
        if d_load[:, self.feeder.source_nodes].any():
            raise AttackError("the reference node must not be attacked")
        if self.fixed_point:
            return self._fixed_point_state(np.asarray(x_hat, dtype=float), d_load, taps)
        return self._newton_state(x_hat, d_load)

    def _newton_state(self, x_hat: np.ndarray, d_load: np.ndarray) -> np.ndarray:
        """The same by a batched Newton method, for a small feeder without regulators."""
        x0 = torch.from_numpy(np.asarray(x_hat, dtype=float))
        n = len(self._others)
        change = np.zeros((len(x0), self._pf.n_measurements))
        change[:, :n] = -d_load[:, self._others]               # injection = -load
        change[:, n : 2 * n] = -(d_load * self.q_per_p)[:, self._others]
        goal = self._pf(x0) + torch.from_numpy(change)
        x = x0.clone()
        active = np.flatnonzero(d_load.any(axis=1))            # untouched steps keep c = 0
        if not len(active):
            return x.numpy()
        xa, ga = x[active], goal[active]
        for _ in range(self.common["newton_max_iterations"]):
            step = torch.linalg.solve(self._pf.jacobian(xa), ga - self._pf(xa))
            xa = xa + step
            if not torch.isfinite(xa).all():
                break
            if step.abs().max() < self.common["newton_tolerance"]:
                x[active] = xa
                return x.numpy()
        raise AttackError("the attacker's power flow did not converge")

    def evaluate(self, x: np.ndarray, taps: np.ndarray) -> np.ndarray:
        """h(x) per row, each with its own taps."""
        out = np.empty((len(x), self.h.n_measurements))
        for t, rows in self._by_taps(taps).items():
            out[rows] = self.h_at(t)(torch.from_numpy(x[rows])).numpy()
        return out

    def _estimated_load(self, x: np.ndarray, taps: np.ndarray) -> np.ndarray:
        """Net active load at every node outside the reference bus, as the operator estimates it."""
        if not self.fixed_point:
            return -self._pf(torch.from_numpy(x)).numpy()[:, : len(self._others)]
        out = np.empty((len(x), len(self._others)))
        for t, rows in self._by_taps(taps).items():
            v = self._phasors(x[rows])
            out[rows] = -(v * np.conj((self.feeder.ybus(t) @ v.T).T)).real[:, self._others]
        return out

    # ---- plans ---------------------------------------------------------------
    def _connected(self, size: int, rng, start: int | None = None, inside=None) -> list[int]:
        """Random connected set of load buses, grown from a random bus."""
        allowed = set(self.load_nodes if inside is None else inside)
        chosen = [int(rng.choice(sorted(allowed))) if start is None else start]
        while len(chosen) < size:
            border = sorted({j for i in chosen for j in self.graph.neighbors(i)} & allowed - set(chosen))
            if not border:  # the seed bus sits in a part that is too small
                if start is not None:
                    raise AttackError("cannot grow the target set")
                chosen = [int(rng.choice(sorted(allowed)))]
                continue
            chosen.append(int(rng.choice(border)))
        return chosen

    @staticmethod
    def _int(rng, bounds) -> int:
        return int(rng.integers(bounds[0], bounds[1] + 1))

    def _level(self, targets, fraction, rng) -> np.ndarray:
        """False load per node; fraction is a number or a [low, high] range drawn per bus."""
        out = np.zeros(self.feeder.n_nodes)
        f = rng.uniform(*fraction, len(targets)) if isinstance(fraction, list) else [fraction] * len(targets)
        for bus, share in zip(targets, f):
            out[self.nodes_at[bus]] = share * self.peak[self.nodes_at[bus]]
        return out

    def _plan(self, scenario: str, rng) -> Plan:
        code = self.stage_code
        sign = float(rng.choice([-1, 1]))
        if scenario in ("s2", "s4"):
            c = self.c.require("s2_single_step" if scenario == "s2" else "s4_coordinated")
            k, steps = self._int(rng, c["n_targets"]), self._int(rng, c["duration"])
            targets = (rng.choice(self.load_nodes, k, replace=False).tolist() if scenario == "s2"
                       else self._connected(k, rng))
            d = np.tile(sign * self._level(targets, c["load_fraction"], rng), (steps, 1))
            return Plan(d, np.full(steps, code["strike"]), {})
        if scenario == "s3":
            c = self.c.require("s3_ramp")
            targets = rng.choice(self.load_nodes, self._int(rng, c["n_targets"]), replace=False).tolist()
            ramp = int(rng.choice(c["ramp_steps"]))
            shape = np.r_[np.arange(1, ramp + 1) / ramp, np.ones(c["hold_steps"])]
            d = shape[:, None] * sign * self._level(targets, c["load_fraction"], rng)
            return Plan(d, np.full(len(d), code["ramp"]), {"ramp_steps": ramp})
        if scenario == "s5":
            return self._campaign(sign, rng)
        raise ValueError(f"unknown scenario {scenario!r}")

    def _campaign(self, sign: float, rng) -> Plan:
        c, code = self.c.require("s5_campaign"), self.stage_code
        strike = self._connected(self._int(rng, c["strike"]["n_targets"]), rng)
        probe = [int(rng.choice(strike))]
        ramp = self._connected(self._int(rng, c["ramp"]["n_targets"]), rng, probe[0], strike)

        steps = {s: self._int(rng, c[s]["duration"]) for s in ("probe", "ramp", "strike", "cover_up")}
        on = rng.random(steps["probe"]) < c["probe"]["active_probability"]
        parts = [on[:, None] * self._level(probe, c["probe"]["load_fraction"], rng)]
        rise = np.arange(1, steps["ramp"] + 1) / steps["ramp"]
        parts.append(rise[:, None] * self._level(ramp, c["ramp"]["load_fraction_end"], rng))
        top = self._level(strike, c["strike"]["load_fraction"], rng)
        parts.append(np.tile(top, (steps["strike"], 1)))
        names = ["probe", "ramp", "strike"]
        if rng.random() < c["cover_up"]["enabled_probability"]:
            k = steps["cover_up"]
            parts.append((1 - np.arange(1, k + 1) / (k + 1))[:, None] * top)
            names.append("cover_up")
        stage = np.concatenate([np.full(len(p), code[s]) for p, s in zip(parts, names)])
        return Plan(sign * np.vstack(parts), stage, {"stages": {s: len(p) for s, p in zip(names, parts)}})

    # ---- episodes ------------------------------------------------------------
    def _random_meters(self, start: int, z: np.ndarray, rng) -> Episode | None:
        c = self.c.require("s1_random")
        steps = self._int(rng, c["duration"])
        meters = np.sort(rng.choice(self.meters, self._int(rng, c["n_meters"]), replace=False))
        if start + steps > len(z):
            return None
        eps = rng.uniform(*c["epsilon_abs"], len(meters)) * rng.choice([-1, 1], len(meters))
        a = np.zeros((steps, z.shape[1]))
        a[:, meters] = eps * z[start : start + steps, meters]
        nodes = np.unique(self.sensor_node[meters])
        return Episode("s1", start, np.full(steps, self.stage_code["strike"]), a, None, [nodes] * steps,
                       {"meters": meters.tolist(), "epsilon": eps.tolist()})

    def _false_generation(self, x_hat: np.ndarray, d: np.ndarray, taps: np.ndarray) -> bool:
        """Would a load bus without PV appear to generate? Needs no power flow."""
        lowered = (d[:, self._others] < 0) & self.no_pv[self._others]
        if not lowered.any():
            return False
        load = self._estimated_load(x_hat, taps)
        return bool(((load + d[:, self._others] < 0) & lowered).any())

    def _implausible_voltage(self, x_att: np.ndarray) -> bool:
        low, high = self.common["plausible_v_range_pu"]
        vm = self.h.unpack_state(torch.from_numpy(x_att))[0].numpy()
        return bool(vm.min() < low or vm.max() > high)

    def _clear_rounding(self, a: np.ndarray, d_load: np.ndarray) -> None:
        """P and Q meters at nodes without a false load do not change. Rounding next to the
        near-zero impedances reaches 1e-10 there, too close to the label threshold."""
        meters = np.array([k for k, s in enumerate(self.sensors) if s.measurement.type in ("p_inj", "q_inj")])
        idle = d_load[:, [self.sensors[k].measurement.index for k in meters]] == 0
        part = a[:, meters]
        if np.abs(part[idle]).max(initial=0) > self.common["compromised_threshold"]:
            raise AttackError("a meter without a false load would change")
        part[idle] = 0.0
        a[:, meters] = part

    def make(self, scenario: str, start: int, z: np.ndarray, x_hat: np.ndarray, rng) -> Episode | None:
        """Episode beginning at row ``start`` of z and x_hat. None if it would not fit before the end."""
        if scenario == "s1":
            return self._random_meters(start, z, rng)
        rejected = {}
        if start < len(x_hat):
            self.graph = self._graph_at(tuple(self._taps_of(start, start + 1, len(x_hat))[0]))
        for _ in range(self.common["max_redraws"]):
            plan = self._plan(scenario, rng)
            stop = start + len(plan.d_load)
            if stop > len(x_hat):
                return None
            xh, taps = x_hat[start:stop], self._taps_of(start, stop, len(x_hat))
            check = self.common["plausible_only"]
            if check and self.common["no_false_generation"] and self._false_generation(xh, plan.d_load, taps):
                rejected["false generation"] = rejected.get("false generation", 0) + 1
                continue
            xa = self.shifted_state(xh, plan.d_load, taps)
            if check and self._implausible_voltage(xa):
                rejected["voltage"] = rejected.get("voltage", 0) + 1
                continue
            a = self.evaluate(xa, taps) - self.evaluate(xh, taps)
            a[~plan.d_load.any(axis=1)] = 0.0
            if np.abs(a[:, self.pmu]).max(initial=0) > 0:
                raise AttackError("the attack would change a PMU reading")
            if np.abs(a[:, self.virtual]).max(initial=0) > self.common["compromised_threshold"]:
                raise AttackError("the attack would need to change a virtual measurement")
            a[:, self.virtual] = 0.0  # what is left there is rounding
            if self.fixed_point:
                self._clear_rounding(a, plan.d_load)
            targets = [np.flatnonzero(row) for row in plan.d_load]
            return Episode(scenario, start, plan.stage, a, xa - xh, targets,
                           plan.info | {"rejected": rejected, "d_load": plan.d_load})
        raise AttackError(f"{scenario}: no plausible episode at row {start} in "
                          f"{self.common['max_redraws']} draws: {rejected}")

    # ---- labels --------------------------------------------------------------
    def labels(self, episodes: list[Episode], index: pd.DatetimeIndex, meas_ids: list[str]) -> pd.DataFrame:
        """Ground truth per step. Steps of an S5 probe with no injection count as normal, but
        keep their episode_id so that campaigns can be evaluated as a whole."""
        n, limit = len(index), self.common["compromised_threshold"]
        head = {k: np.zeros(n, dtype=np.int8) for k in ("y_attack", "y_scenario", "y_stage")}
        head["episode_id"] = np.full(n, -1, dtype=np.int32)
        y_bus = np.zeros((n, self.feeder.n_nodes), dtype=np.int8)
        y_meas = np.zeros((n, len(meas_ids)), dtype=np.int8)
        code = self.c.require("labels.scenario")
        for number, ep in enumerate(episodes):
            rows = np.arange(ep.start, ep.start + ep.length)
            if (head["episode_id"][rows] >= 0).any():
                raise AttackError("episodes overlap")
            head["episode_id"][rows] = number
            hit = np.abs(ep.a) > limit
            on = hit.any(axis=1)
            y_meas[rows] = hit
            head["y_attack"][rows] = on
            head["y_scenario"][rows] = np.where(on, code[ep.scenario], code["normal"])
            head["y_stage"][rows] = np.where(on, ep.stage, self.stage_code["normal"])
            for row, active, nodes in zip(rows, on, ep.targets):
                if active:
                    y_bus[row, nodes] = 1
        return pd.concat([
            pd.DataFrame(head, index),
            pd.DataFrame(y_bus, index, [f"y_bus:{b.id}" for b in self.feeder.nodes]),
            pd.DataFrame(y_meas, index, [f"y_meas:{i}" for i in meas_ids]),
        ], axis=1)
