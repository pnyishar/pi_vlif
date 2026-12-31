"""Weighted-least-squares state estimation with chi-square and LNR bad-data tests.

    minimise J(x) = sum(((z - h(x)) / sigma)^2)   by Gauss-Newton

Each step solves the weighted linear problem by QR instead of forming G = H' R^-1 H,
which would square the condition number. The regulator taps are known to the estimator, so
every step uses the h(x) of its own tap positions. Virtual measurements are constraints, not
meters: they count in J but the LNR test does not look for bad data among them.

NaN readings are treated as missing. A step is observable if the remaining readings determine every
state (see WLSEstimator.observable) and at least one is redundant. Even then the estimate may not
converge, because some loads are known only through noisy |V| readings. Neither case is an alarm.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
import scipy.linalg
import torch
from scipy.stats import chi2

from sim.config import Config, load_config
from sim.feeders.base import FeederModel
from sim.measurement.hx import MeasurementFunction
from sim.measurement.placement import Sensor


@dataclass(frozen=True)
class Estimate:
    x: np.ndarray
    converged: bool
    iterations: int
    J: float                    # weighted sum of squared residuals
    dof: int                    # used measurements - states
    chi2_threshold: float
    chi2_alarm: bool
    residual: np.ndarray        # z - h(x), NaN where the reading is missing
    normalized: np.ndarray      # |r| / sqrt(Omega_ii), NaN if missing, critical or virtual
    lnr: float                  # largest normalized residual
    lnr_index: int              # its measurement, -1 if there is none
    lnr_alarm: bool
    observable: bool = True     # False: too few readings, no estimate and no test


@lru_cache(maxsize=None)
def chi2_threshold(dof: int, confidence: float) -> float:
    return float(chi2.ppf(confidence, dof))


class WLSEstimator:
    def __init__(self, h: MeasurementFunction, sigma: np.ndarray, cfg: Config, start: np.ndarray | None = None,
                 virtual: np.ndarray | None = None):
        """``start`` is the state to begin from without an earlier estimate; default 1 p.u., 0 rad."""
        self.h = h
        self.start = start
        self.metered = np.ones(h.n_measurements, bool) if virtual is None else ~np.asarray(virtual, bool)
        self.sigma = np.asarray(sigma, dtype=float)
        if self.sigma.shape != (h.n_measurements,) or not (self.sigma > 0).all():
            raise ValueError("need one positive sigma per measurement")
        self.tol = cfg.require("estimation.tolerance")
        self.max_iter = cfg.require("estimation.max_iterations")
        self.confidence = cfg.require("estimation.chi2_confidence")
        self.lnr_limit = cfg.require("estimation.lnr_threshold")
        self.min_accuracy_left = load_config("observability").require("min_accuracy_left")
        self._q: np.ndarray | None = None
        self._known: dict[bytes, bool] = {}  # attacks do not change which readings are there
        self.critical_ratio = cfg.require("estimation.critical_ratio")

    def flat_start(self) -> np.ndarray:
        if self.start is not None:
            return self.start.copy()
        n = self.h.n_nodes
        return self.h.pack_state(np.ones(n), np.zeros(n)).numpy()

    def _linearize(self, x: np.ndarray, z: np.ndarray, used: np.ndarray):
        """Weighted residual and Jacobian of the available measurements."""
        xt = torch.from_numpy(x)
        r = (z - self.h(xt).numpy())[used] / self.sigma[used]
        jac = self.h.jacobian_numpy(x)[used] / self.sigma[used, None]
        return r, jac

    def observable(self, used: np.ndarray) -> bool:
        """Do the readings in ``used`` determine every state, with at least one to spare?

        With H = QR (weighted, all readings, start state), the smallest singular value of the rows of
        Q in use says how much accuracy the worst state keeps. Unlike the rank of H itself this has
        no scale, so near-zero impedances do not blur the result.
        """
        if used.sum() <= self.h.n_states:
            return False
        if used.all():
            return True  # Step 5 checks the rank with all readings
        key = used.tobytes()
        if key not in self._known:
            if self._q is None:
                jac = self.h.jacobian_numpy(self.flat_start()) / self.sigma[:, None]
                self._q = scipy.linalg.qr(jac, mode="economic")[0]
            # The few lost rows give 1 - s^2 quickly. It is precise enough unless almost nothing is left.
            lost = np.linalg.svd(self._q[~used], compute_uv=False)[0]
            left = np.sqrt(max(1 - lost**2, 0.0))
            if left < 1e-6:
                left = np.linalg.svd(self._q[used], compute_uv=False)[-1]
            self._known[key] = bool(left > self.min_accuracy_left)
        return self._known[key]

    def solve(self, z: np.ndarray, x0: np.ndarray | None = None) -> Estimate:
        z = np.asarray(z, dtype=float)
        used = np.isfinite(z)
        dof = int(used.sum()) - self.h.n_states
        if not used.all() and not self.observable(used):
            nothing = np.full(len(z), np.nan)
            return Estimate(np.full(self.h.n_states, np.nan), False, 0, np.nan, dof, np.nan, False, nothing,
                            nothing.copy(), np.nan, -1, False, False)
        x = self.flat_start() if x0 is None else np.array(x0, dtype=float)
        converged = False
        for iteration in range(1, self.max_iter + 1):
            r, jac = self._linearize(x, z, used)
            # The last column of R of [H r] is Q'r, so Q itself is not needed here.
            tri = scipy.linalg.qr(np.column_stack([jac, r]), mode="r", overwrite_a=True)[0]
            n = self.h.n_states
            try:
                step = scipy.linalg.solve_triangular(tri[:n, :n], tri[:n, n])
            except np.linalg.LinAlgError:  # exactly singular away from the start state
                break
            x = x + step
            if not np.isfinite(x).all():
                break
            if np.abs(step).max() < self.tol:
                converged = True
                break
        return self._bad_data(x, z, used, dof, converged, iteration)

    def _bad_data(self, x, z, used, dof, converged, iterations) -> Estimate:
        m = len(z)
        residual, normalized = np.full(m, np.nan), np.full(m, np.nan)
        limit = chi2_threshold(dof, self.confidence)
        if not converged:
            # With every reading at hand this is suspicious: raise both alarms, as an operator would.
            alarm = bool(used.all())
            return Estimate(x, False, iterations, np.nan, dof, limit, alarm, residual, normalized,
                            np.nan, -1, alarm)
        r, jac = self._linearize(x, z, used)
        q = scipy.linalg.qr(jac, mode="economic")[0]
        # Omega = R - H G^-1 H'. In weighted form its diagonal is 1 - sum(Q^2).
        omega = 1.0 - (q**2).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            testable = (omega > self.critical_ratio) & self.metered[used]
            rn = np.where(testable, np.abs(r) / np.sqrt(omega), np.nan)
        residual[used] = r * self.sigma[used]
        normalized[used] = rn
        J = float(r @ r)
        some = np.isfinite(normalized).any()
        k = int(np.nanargmax(normalized)) if some else -1
        lnr = float(normalized[k]) if some else np.nan
        return Estimate(x, True, iterations, J, dof, limit, J > limit, residual, normalized,
                        lnr, k, bool(some and lnr > self.lnr_limit))

    def run(self, z: np.ndarray, x0: np.ndarray | None = None) -> list[Estimate]:
        """Estimate consecutive steps, each warm-started from the last converged one."""
        return _run_chain([self] * len(z), z, x0)


def _run_chain(estimators, z, x0) -> list[Estimate]:
    out = []
    for estimator, row in zip(estimators, z):
        est = estimator.solve(row, x0)
        if not est.observable:
            out.append(est)  # keep the last estimate as the start for the next step
            continue
        if not est.converged and x0 is not None:
            est = estimator.solve(row)  # a poor warm start must not cause a failure
        elif est.chi2_alarm and x0 is not None and not np.isfinite(row).all():
            # With readings missing, a warm start can lead to a wrong solution, which would then be
            # handed on from step to step. Try the usual start too and keep the better fit.
            again = estimator.solve(row)
            if again.converged and again.J < est.J:
                est = again
        x0 = est.x if est.converged else None
        out.append(est)
    return out


class FeederEstimator:
    """One WLSEstimator per tap configuration, built when first needed."""

    def __init__(self, feeder: FeederModel, sensors: Sequence[Sensor], sigma: np.ndarray, cfg: Config):
        self.feeder, self.sigma, self.cfg = feeder, sigma, cfg
        self.measurements = [s.measurement for s in sensors]
        self.virtual = np.array([s.device == "virtual" for s in sensors])
        self._by_taps: dict[tuple[int, ...], WLSEstimator] = {}

    def at(self, taps=()) -> WLSEstimator:
        taps = tuple(int(t) for t in taps)
        if len(taps) != len(self.feeder.setting_columns):
            raise ValueError(f"need the {len(self.feeder.setting_columns)} values of the network setting, got {len(taps)}")
        if taps not in self._by_taps:
            h = MeasurementFunction.from_feeder(self.feeder, self.measurements,
                                                self.cfg.require("state.ref_vm_in_state"), taps)
            start = h.pack_state(*self.feeder.start_voltage(taps)).numpy()
            self._by_taps[taps] = WLSEstimator(h, self.sigma, self.cfg, start, self.virtual)
        return self._by_taps[taps]

    def run(self, z: np.ndarray, taps: np.ndarray, x0: np.ndarray | None = None) -> list[Estimate]:
        """Consecutive steps with one row of taps each, warm-started across tap changes."""
        if len(z) != len(taps):
            raise ValueError("need one row of taps per step")
        return _run_chain([self.at(t) for t in taps], z, x0)


def results_frame(estimates: list[Estimate], index, ids: list[str]) -> pd.DataFrame:
    """Scalar results per step."""
    return pd.DataFrame(
        {
            "converged": [e.converged for e in estimates],
            "iterations": [e.iterations for e in estimates],
            "J": [e.J for e in estimates],
            "dof": [e.dof for e in estimates],
            "chi2_threshold": [e.chi2_threshold for e in estimates],
            "chi2_alarm": [e.chi2_alarm for e in estimates],
            "lnr": [e.lnr for e in estimates],
            "lnr_measurement": [ids[e.lnr_index] if e.lnr_index >= 0 else "" for e in estimates],
            "lnr_alarm": [e.lnr_alarm for e in estimates],
            "observable": [e.observable for e in estimates],
        },
        index=index,
    )
