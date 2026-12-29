"""Weighted-least-squares state estimation with chi-square and LNR bad-data tests.

    minimise J(x) = sum(((z - h(x)) / sigma)^2)   by Gauss-Newton

Each step solves the weighted linear problem by QR instead of forming G = H' R^-1 H,
which would square the condition number. NaN readings are treated as missing.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
import scipy.linalg
import torch
from scipy.stats import chi2

from sim.config import Config
from sim.measurement.hx import MeasurementFunction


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
    normalized: np.ndarray      # |r| / sqrt(Omega_ii), NaN if missing or critical
    lnr: float                  # largest normalized residual
    lnr_index: int              # its measurement, -1 if there is none
    lnr_alarm: bool


@lru_cache(maxsize=None)
def chi2_threshold(dof: int, confidence: float) -> float:
    return float(chi2.ppf(confidence, dof))


class WLSEstimator:
    def __init__(self, h: MeasurementFunction, sigma: np.ndarray, cfg: Config):
        self.h = h
        self.sigma = np.asarray(sigma, dtype=float)
        if self.sigma.shape != (h.n_measurements,) or not (self.sigma > 0).all():
            raise ValueError("need one positive sigma per measurement")
        self.tol = cfg.require("estimation.tolerance")
        self.max_iter = cfg.require("estimation.max_iterations")
        self.confidence = cfg.require("estimation.chi2_confidence")
        self.lnr_limit = cfg.require("estimation.lnr_threshold")
        self.critical_ratio = cfg.require("estimation.critical_ratio")

    def flat_start(self) -> np.ndarray:
        n = self.h.n_nodes
        return self.h.pack_state(np.ones(n), np.zeros(n)).numpy()

    def _linearize(self, x: np.ndarray, z: np.ndarray, used: np.ndarray):
        """Weighted residual and Jacobian of the available measurements."""
        xt = torch.from_numpy(x)
        r = (z - self.h(xt).numpy())[used] / self.sigma[used]
        jac = self.h.jacobian(xt).numpy()[used] / self.sigma[used, None]
        return r, jac

    def solve(self, z: np.ndarray, x0: np.ndarray | None = None) -> Estimate:
        z = np.asarray(z, dtype=float)
        used = np.isfinite(z)
        dof = int(used.sum()) - self.h.n_states
        if dof <= 0:
            raise ValueError("no redundancy left: cannot test for bad data")
        x = self.flat_start() if x0 is None else np.array(x0, dtype=float)
        converged = False
        for iteration in range(1, self.max_iter + 1):
            r, jac = self._linearize(x, z, used)
            q, tri = scipy.linalg.qr(jac, mode="economic")
            step = scipy.linalg.solve_triangular(tri, q.T @ r)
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
            # No valid estimate: raise both alarms, as an operator would.
            return Estimate(x, False, iterations, np.nan, dof, limit, True, residual, normalized,
                            np.nan, -1, True)
        r, jac = self._linearize(x, z, used)
        q = scipy.linalg.qr(jac, mode="economic")[0]
        # Omega = R - H G^-1 H'. In weighted form its diagonal is 1 - sum(Q^2).
        omega = 1.0 - (q**2).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rn = np.where(omega > self.critical_ratio, np.abs(r) / np.sqrt(omega), np.nan)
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
        out = []
        for row in z:
            est = self.solve(row, x0)
            if not est.converged and x0 is not None:
                est = self.solve(row)  # a poor warm start must not cause a failure
            x0 = est.x if est.converged else None
            out.append(est)
        return out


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
        },
        index=index,
    )
