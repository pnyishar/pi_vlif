"""Step 8: write the final dataset to data/processed/<feeder>/.

    python -m sim.assemble.build data_33bus
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one thread per worker process

import json
import platform
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from multiprocessing import get_context

import numpy as np
import pandas as pd

from sim.assemble.admittance import save_admittances, setting_file
from sim.assemble.splits import TEST_SETS, place_episodes, split_rows
from sim.config import REPO_ROOT, Config, interim_dir, load_config, processed_dir
from sim.estimation.parallel import read_taps
from sim.seeding import make_rng

PACKAGES = ("numpy", "scipy", "pandas", "pyarrow", "torch", "pandapower", "opendssdirect.py", "numba")
_ctx = None


def git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "uncommitted_changes": bool(run("status", "--porcelain"))}


def readings_frame(index, z: np.ndarray, missing: np.ndarray, ids: list[str]) -> pd.DataFrame:
    """timestamp, one column per measurement, one missing:<id> flag per measurement."""
    return pd.concat([
        pd.DataFrame({"timestamp": index}),
        pd.DataFrame(np.where(missing, np.nan, z), columns=ids),
        pd.DataFrame(missing, columns=[f"missing:{i}" for i in ids]),
    ], axis=1)


def _start(cfg_dict: dict, attack_dict: dict, name: str) -> None:
    global _ctx
    import torch

    from attacks.check import load_context

    torch.set_num_threads(1)
    cfg, acfg = Config(cfg_dict), Config(attack_dict)
    feeder, base, est, ids, lib, z, x_hat, clean = load_context(cfg, acfg)
    full = pd.read_parquet(base / "measurements" / "z.parquet", columns=[ids[0]]).index
    rows = split_rows(full, cfg)["test"]
    keep = z.index.isin(full[rows])
    lib.taps = lib.taps[keep]  # the library now works on the shorter test period
    missing = pd.read_parquet(base / "measurements" / "missing.parquet").iloc[rows].to_numpy()
    if missing.any():  # the attacks still follow from the complete readings, as in the base dataset
        clean = pd.read_parquet(base / "estimation" / "missing_test.parquet").loc[clean.index]
    _ctx = (cfg, est, ids, lib, z[keep], x_hat[keep], clean[keep], missing, REPO_ROOT / name)


def _build_test_set(job: tuple[str, int]) -> dict:
    from sim.estimation.wls import results_frame

    kind, k = job
    cfg, est, ids, lib, z, x_hat, clean, missing, out = _ctx
    zv = z.to_numpy()
    rng = make_rng(cfg.require("seed"), lib.feeder.name, "test_set", kind, k)
    episodes = place_episodes(kind, lib, zv, x_hat.to_numpy(), cfg, rng)
    a = np.zeros_like(zv)
    bdd = clean.copy()
    for ep in episodes:
        rows = slice(ep.start, ep.start + ep.length)
        a[rows] = ep.a
        results = results_frame(est.run(np.where(missing[rows], np.nan, zv[rows] + ep.a), lib.taps[rows]), z.index[rows], ids)
        # Steps without injection keep the clean result exactly.
        on = (ep.a != 0).any(axis=1)
        for col in bdd:
            values = bdd[col].to_numpy().copy()
            values[np.arange(ep.start, ep.start + ep.length)[on]] = results[col].to_numpy()[on]
            bdd[col] = values

    name = f"test_{kind}_seed{k}"
    labels = lib.labels(episodes, z.index, ids).reset_index(drop=True)
    labels[[f"y_meas:{i}" for i in ids]] *= (~missing).astype(np.int8)  # a lost reading is not falsified
    labels.insert(0, "timestamp", z.index)
    readings_frame(z.index, zv + a, missing, ids).to_parquet(out / f"{name}.parquet", index=False)
    labels.to_parquet(out / "labels" / f"{name}.parquet", index=False)
    nodes = lib.feeder.nodes
    (out / "labels" / f"{name}_episodes.json").write_text(json.dumps([
        {"episode_id": i, "scenario": ep.scenario, "start": str(z.index[ep.start]), "steps": ep.length,
         "target_buses": [nodes[j].id for j in np.unique(np.concatenate(ep.targets)).astype(int)],
         "stages": ep.info.get("stages"), "meters": [ids[j] for j in ep.info.get("meters", [])]}
        for i, ep in enumerate(episodes)], indent=1))
    attack = pd.DataFrame(a, columns=ids)
    attack.insert(0, "timestamp", z.index)
    attack.to_parquet(out / "truth" / f"attack_{name[5:]}.parquet", index=False)
    bdd.reset_index(names="timestamp").to_parquet(out / "baseline_bdd" / f"{name}.parquet", index=False)
    return {"set": name, "episodes": len(episodes)}


def main() -> int:
    cfg, acfg = load_config(sys.argv[1]), load_config("attacks")
    from sim.feeders import load_feeder

    feeder = load_feeder(cfg)
    base = interim_dir(cfg)
    out = processed_dir(cfg)
    rel = str(out.relative_to(REPO_ROOT))
    if out.exists():
        # Only ever replaces a folder that this program wrote.
        if not (out / "meta.json").is_file():
            raise RuntimeError(f"{out} exists but holds no meta.json; not overwriting it")
        if "--replace" not in sys.argv:
            raise RuntimeError(f"{rel} is already built; pass --replace to build it again")
        shutil.rmtree(out)
    for d in ("labels", "truth", "baseline_bdd"):
        (out / d).mkdir(parents=True)

    git = git_state()
    z = pd.read_parquet(base / "measurements" / "z.parquet")
    missing = pd.read_parquet(base / "measurements" / "missing.parquet")
    sensors = json.loads((base / "measurements" / "sensors.json").read_text())
    ids = [s["id"] for s in sensors]
    state = pd.read_parquet(base / "truth" / "state.parquet")
    noise_free = pd.read_parquet(base / "truth" / "measurements.parquet")[ids]
    rows = split_rows(z.index, cfg)

    taps = read_taps(base)
    configurations, y_index = np.unique(taps, axis=0, return_inverse=True)
    save_admittances(out / "Y.npz", feeder, configurations)
    if feeder.setting_columns:
        for name, r in rows.items():
            frame = pd.DataFrame(taps[r], columns=feeder.setting_columns)
            frame.insert(0, "timestamp", z.index[r])
            frame["y_index"] = y_index.ravel()[r]
            frame.to_parquet(out / setting_file(feeder.setting_columns, name), index=False)
    switching = cfg.to_dict()["feeder"].get("switching")
    (out / "topology.json").write_text(json.dumps(({} if not switching else {"switching": switching}) | {
        "nodes": [n.id for n in feeder.nodes], "reference_node": feeder.nodes[feeder.slack].id,
        "edges": [{"id": b.id, "from": feeder.nodes[b.from_node].id, "to": feeder.nodes[b.to_node].id,
                   "kind": b.kind, "in_service": b.in_service, "is_tie": b.is_tie} for b in feeder.branches]}, indent=1))
    (out / "meta.json").write_text(json.dumps({
        "feeder": feeder.name,
        "nodes": [{"id": n.id, "bus": n.bus, "phase": n.phase} for n in feeder.nodes],
        "measurements": sensors,
        "state": {"order": "angle of non-reference nodes, then |V| of "
                           + ("all nodes" if cfg.require("state.ref_vm_in_state") else "non-reference nodes"),
                  "ref_vm_in_state": cfg.require("state.ref_vm_in_state")},
        "regulators": feeder.regulators, "setting_columns": feeder.setting_columns,
        "bases": {"s_base_mva": feeder.s_base_mva, "v_base_kv": sorted({round(v, 6) for v in feeder.v_base_kv.tolist()})},
        "units": "p.u. and radians; injection = generation - load, so a load is a negative injection",
        "time": "each row is the START of a 15-minute interval, local standard time",
        "assignment": json.loads((base / "assignment.json").read_text()),
        "variant": cfg.to_dict().get("variant"), "config": cfg.to_dict(), "attack_config": acfg.to_dict(),
        "config_hash": cfg.hash(), "attack_config_hash": acfg.hash(),
        "python": platform.python_version(), "packages": {p: version(p) for p in PACKAGES}, "git": git,
    }, indent=1))
    for name, r in rows.items():
        if name != "test":
            readings_frame(z.index[r], z.to_numpy()[r], missing.to_numpy()[r], ids).to_parquet(out / f"{name}.parquet", index=False)
        for label, frame in (("state", state), ("measurements", noise_free)):
            frame.iloc[r].reset_index(names="timestamp").to_parquet(out / "truth" / f"{label}_{name}.parquet", index=False)

    # Long sets first keeps the processes evenly loaded.
    order = sorted(TEST_SETS, key=lambda s: ("s5", "mixed", "s3", "s4", "s2", "s1").index(s))
    jobs = [(s, k) for s in order for k in range(cfg.require("splits.test_sets.n_seeds"))]
    workers = cfg.require("estimation").get("workers", cfg.require("powerflow.workers"))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                             initializer=_start, initargs=(cfg.to_dict(), acfg.to_dict(), rel)) as pool:
        for done in pool.map(_build_test_set, jobs):
            print(done, flush=True)

    from sim.assemble.verify import verify

    return verify(cfg, acfg)


if __name__ == "__main__":
    raise SystemExit(main())
