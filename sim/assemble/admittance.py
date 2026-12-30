"""Y.npz: Ybus and from-end branch admittances, for one network or for many tap configurations.

Without regulators the file holds one CSR matrix each: <ybus or yf>_<data, indices, indptr, shape>.
With regulators the sparsity pattern is shared and <ybus or yf>_data has one row per tap
configuration; ``tap_configurations`` holds the taps of that row and ``regulators`` their names.
A switching event is stored in the same way, with the topology number in place of the taps.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp

from sim.feeders.base import FeederModel


def _shared_pattern(matrices: list[sp.csr_matrix]) -> tuple[np.ndarray, sp.csr_matrix]:
    pattern = sp.csr_matrix(matrices[0].shape)
    for m in matrices:
        pattern = pattern + abs(m)
    pattern = pattern.tocsr()
    pattern.sort_indices()
    r = np.repeat(np.arange(pattern.shape[0]), np.diff(pattern.indptr))
    return np.stack([np.asarray(m.tocsr()[r, pattern.indices]).ravel() for m in matrices]), pattern


def setting_file(columns: list[str], split: str) -> str:
    """Name of the file with the network setting of every step."""
    return f"{'taps' if columns[0].startswith('tap:') else 'topology'}_{split}.parquet"


def save_admittances(path: Path, feeder: FeederModel, configurations: np.ndarray) -> None:
    out = {}
    if not feeder.setting_columns:
        for name, m in (("ybus", feeder.ybus()), ("yf", feeder.yf())):
            out |= {f"{name}_{k}": getattr(m, k) for k in ("data", "indices", "indptr", "shape")}
    else:
        taps = [tuple(int(v) for v in row) for row in configurations]
        for name, get in (("ybus", feeder.ybus), ("yf", feeder.yf)):
            data, pattern = _shared_pattern([get(t) for t in taps])
            out |= {f"{name}_data": data, f"{name}_indices": pattern.indices,
                    f"{name}_indptr": pattern.indptr, f"{name}_shape": pattern.shape}
        out |= {"tap_configurations": np.array(taps), "regulators": np.array(feeder.regulators or feeder.setting_columns)}
    np.savez_compressed(path, **out)


def load_admittances(path: Path, index: int = 0) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """(Ybus, Yf) of one tap configuration; ``index`` is y_index in the tap files."""
    with np.load(path) as f:
        return tuple(sp.csr_matrix((f[f"{n}_data"] if f[f"{n}_data"].ndim == 1 else f[f"{n}_data"][index],
                                    f[f"{n}_indices"], f[f"{n}_indptr"]), shape=tuple(f[f"{n}_shape"]))
                     for n in ("ybus", "yf"))
