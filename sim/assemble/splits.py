"""Chronological splits and random placement of attack episodes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from attacks.library import SCENARIOS, AttackError, AttackLibrary, Episode
from sim.config import Config

TEST_SETS = (*SCENARIOS, "mixed")


def split_rows(index: pd.DatetimeIndex, cfg: Config) -> dict[str, np.ndarray]:
    """Row numbers of train, val and test. The first gap_days of val and test are dropped."""
    c = cfg.require("splits")
    out = {}
    for name in ("train", "val", "test"):
        rows = np.flatnonzero(index.month.isin(c[f"{name}_months"]))
        if name != "train":
            rows = rows[index[rows] >= index[rows[0]] + pd.Timedelta(days=c["gap_days"])]
        if (np.diff(rows) != 1).any():
            raise ValueError(f"{name} months are not consecutive")
        out[name] = rows
    if not out["train"][-1] < out["val"][0] <= out["val"][-1] < out["test"][0]:
        raise ValueError("splits are not in chronological order")
    return out


def fits(start: int, length: int, placed: list[Episode], gap: int) -> bool:
    return all(start >= e.start + e.length + gap or start + length + gap <= e.start for e in placed)


def attacked_steps(ep: Episode, limit: float) -> int:
    return int((np.abs(ep.a).max(axis=1) > limit).sum())


def place_episodes(kind: str, lib: AttackLibrary, z: np.ndarray, x_hat: np.ndarray, cfg: Config,
                   rng: np.random.Generator) -> list[Episode]:
    """Random episodes of one test set, at uniform random times, sorted by time.

    A single-scenario set is filled up to the target attacked share, or until further
    episodes no longer fit while the share is already in the allowed range. The mixed set holds
    a fixed number of episodes per scenario. Sets outside the allowed range are redrawn.
    """
    c = cfg.require("splits.test_sets")
    low, high = c["attacked_fraction_range"]
    n = len(z)
    gap = round(c["min_gap_hours"][kind] * 60 / cfg.require("profiles.resolution_minutes"))
    limit = lib.common["compromised_threshold"]
    for _ in range(c["max_restarts"]):
        todo = [s for s, k in c["mixed_episodes"].items() for _ in range(k)] if kind == "mixed" else None
        placed: list[Episode] = []
        attacked = refused = 0
        for _ in range(c["max_placement_tries"]):
            if (kind == "mixed" and not todo) or (kind != "mixed" and attacked >= c["attacked_fraction_target"] * n):
                break
            if kind != "mixed" and attacked >= low * n and refused >= c["max_refusals_in_range"]:
                break  # long episodes: one more would overshoot the range
            start = int(rng.integers(n))
            if not fits(start, 1, placed, gap):
                continue  # cheap test before the episode is built
            ep = lib.make(todo[0] if todo else kind, start, z, x_hat, rng)
            if ep is None or not fits(start, ep.length, placed, gap):
                refused += 1
                continue
            extra = attacked_steps(ep, limit)
            if attacked + extra > high * n:
                refused += 1
                continue
            placed.append(ep)
            attacked += extra
            refused = 0
            if todo:
                todo.pop(0)
        if not todo and low * n <= attacked <= high * n:
            return sorted(placed, key=lambda e: e.start)
    raise AttackError(f"could not place the episodes of test set {kind!r}")
