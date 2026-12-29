"""Reproducible random streams derived from one global seed.

Each random draw uses its own named stream, for example
``make_rng(seed, "33bus", "noise")``. The name is hashed into the SeedSequence
spawn key, so adding a stream or changing call order never alters the others.
"""
from __future__ import annotations

import hashlib

import numpy as np


def seed_sequence(global_seed: int, *stream: str | int) -> np.random.SeedSequence:
    if not stream:
        raise ValueError("name the random stream, e.g. make_rng(seed, '33bus', 'noise')")
    # repr() keeps 1 and "1" distinct; the separator keeps ("a","b") and ("ab",) distinct.
    digest = hashlib.sha256("\x1f".join(map(repr, stream)).encode()).digest()
    spawn_key = tuple(int.from_bytes(digest[i : i + 4], "little") for i in range(0, 32, 4))
    return np.random.SeedSequence(global_seed, spawn_key=spawn_key)


def make_rng(global_seed: int, *stream: str | int) -> np.random.Generator:
    # PCG64 is named explicitly so a future change of numpy's default has no effect.
    return np.random.Generator(np.random.PCG64(seed_sequence(global_seed, *stream)))
