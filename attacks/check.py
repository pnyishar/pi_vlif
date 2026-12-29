"""Step 7 checks: ``python -m attacks.check data_33bus``.

Builds separate example episodes at random times in the test months, re-runs the state
estimator on the attacked measurements and compares the alarms with those of the clean
measurements on the same steps (same noise).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import torch

from attacks.library import SCENARIOS, AttackLibrary
from sim.config import REPO_ROOT, Config, load_config
from sim.estimation.check import build_estimator
from sim.estimation.parallel import estimate_blocks
from sim.feeders import load_feeder
from sim.measurement.placement import place_sensors, training_rows
from sim.seeding import make_rng


def load_context(cfg: Config, attack_cfg: Config):
    """Everything needed to attack the test months: library, readings, estimates, clean results."""
    feeder = load_feeder(cfg)
    base = REPO_ROOT / "data" / "interim" / feeder.name
    est, ids = build_estimator(feeder, cfg, base)
    truth = pd.read_parquet(base / "truth" / "measurements.parquet")
    injections = truth[[f"p_inj:{n.id}" for n in feeder.nodes]].to_numpy()
    peak = (-injections[training_rows(truth.index, cfg)]).max(axis=0)
    peak[feeder.slack] = 0.0
    lib = AttackLibrary(feeder, place_sensors(feeder, cfg), est.h, peak, cfg, attack_cfg)
    clean = pd.read_parquet(base / "estimation" / "clean_test.parquet")
    x_hat = pd.read_parquet(base / "estimation" / "clean_test_states.parquet")
    z = pd.read_parquet(base / "measurements" / "z.parquet").loc[clean.index]
    return feeder, base, est, ids, lib, z, x_hat, clean


def meter_groups(ep, sensors) -> str:
    types = {sensors[k].measurement.type for k in ep.info["meters"]}
    if "v_mag" in types:
        return "includes a |V| meter"
    if types & {"p_flow", "q_flow"}:
        return "includes a flow sensor, no |V| meter"
    return "only P/Q smart meters"


def main() -> int:
    cfg, acfg = load_config(sys.argv[1]), load_config("attacks")
    feeder, base, est, ids, lib, z, x_hat, clean = load_context(cfg, acfg)
    zv, xv = z.to_numpy(), x_hat.to_numpy()
    counts = acfg.require("checks.episodes")
    rng = make_rng(cfg.require("seed"), feeder.name, "attack_check")
    episodes = {}
    for s in SCENARIOS:
        episodes[s] = []
        while len(episodes[s]) < counts[s]:
            ep = lib.make(s, int(rng.integers(len(z))), zv, xv, rng)
            if ep is not None:
                episodes[s].append(ep)

    flat = [ep for s in SCENARIOS for ep in episodes[s]]
    blocks = [zv[ep.start : ep.start + ep.length] + ep.a for ep in flat]
    # Long episodes first keeps the processes evenly loaded.
    order = np.argsort([-len(b) for b in blocks])
    done = estimate_blocks(cfg, base, [blocks[i] for i in order])
    result = {id(flat[i]): r for i, r in zip(order, done)}

    n_nodes = feeder.n_nodes
    report = {"feeder": feeder.name, "scenarios": {}, "config_hash": cfg.hash(), "attack_config_hash": acfg.hash()}
    checks = {}
    for s in SCENARIOS:
        att, ref, shift, over, meters, at_shifted, redraws, down = [], [], [], [], [], [], {}, 0
        groups: dict[str, list] = {}
        for ep in episodes[s]:
            rows = slice(ep.start, ep.start + ep.length)
            on = np.abs(ep.a).max(axis=1) > acfg.require("common.compromised_threshold")
            frame = result[id(ep)][0][on]
            att.append(frame)
            ref.append(clean.iloc[rows][on])
            meters += (np.abs(ep.a[on]) > acfg.require("common.compromised_threshold")).sum(axis=1).tolist()
            if s == "s1":
                groups.setdefault(meter_groups(ep, lib.sensors), []).append(frame)
                continue
            r = zv[rows] + ep.a - est.h(torch.from_numpy(xv[rows] + ep.c)).numpy()
            at_shifted.append((((r / est.sigma) ** 2).sum(axis=1) / clean["J"].to_numpy()[rows] - 1)[on])
            vm0 = est.h.unpack_state(torch.from_numpy(xv[rows]))[0].numpy()
            vm1 = est.h.unpack_state(torch.from_numpy(xv[rows] + ep.c))[0].numpy()
            shift += np.abs(vm1 - vm0).max(axis=1)[on].tolist()
            inj = [ids.index(f"p_inj:{n.id}") for i, n in enumerate(feeder.nodes) if i != feeder.slack]
            reading = -(zv[rows] + ep.a)[on][:, inj]
            touched = ep.info["d_load"][on][:, 1:n_nodes] != 0
            over += ((reading > lib.peak[1:]) & touched).any(axis=1).tolist()
            down += int(ep.info["d_load"].sum() < 0)
            for k, v in ep.info["rejected"].items():
                redraws[k] = redraws.get(k, 0) + v
        att, ref = pd.concat(att), pd.concat(ref)
        row = {
            "episodes": len(episodes[s]), "attacked_steps": len(att),
            "converged": float(att["converged"].mean()),
            "chi2_rate_attacked": float(att["chi2_alarm"].mean()), "chi2_rate_clean": float(ref["chi2_alarm"].mean()),
            "lnr_rate_attacked": float(att["lnr_alarm"].mean()), "lnr_rate_clean": float(ref["lnr_alarm"].mean()),
            "median_compromised_measurements": float(np.median(meters)),
        }
        if s == "s1":
            row["by_meter_type"] = {
                g: {"episodes": len(f), "attacked_steps": len(pd.concat(f)),
                    "chi2_rate": float(pd.concat(f)["chi2_alarm"].mean()),
                    "lnr_rate": float(pd.concat(f)["lnr_alarm"].mean()),
                    "episodes_with_a_chi2_alarm": float(np.mean([x["chi2_alarm"].any() for x in f]))}
                for g, f in sorted(groups.items())}
        else:
            rel = np.abs(att["J"].to_numpy() / ref["J"].to_numpy() - 1)
            row |= {
                "max_rel_J_change_at_shifted_state": float(np.abs(np.concatenate(at_shifted)).max()),
                "rel_J_change_reestimated": {"median": float(np.median(rel)), "max": float(rel.max())},
                "largest_voltage_shift_pu": {"median": float(np.median(shift)), "max": float(np.max(shift))},
                "share_steps_reading_above_training_peak": float(np.mean(over)),
                "episodes_lowering_load": down, "rejected_draws": redraws,
            }
            checks[f"{s}_J_unchanged_at_shifted_state"] = row["max_rel_J_change_at_shifted_state"] < acfg.require("checks.stealth_j_rel_tol")
            checks[f"{s}_chi2_rate_as_clean"] = abs(row["chi2_rate_attacked"] - row["chi2_rate_clean"]) <= acfg.require("checks.max_alarm_rate_difference")
        checks[f"{s}_estimator_converged"] = row["converged"] == 1.0
        report["scenarios"][s] = row
    report["checks"] = {k: bool(v) for k, v in checks.items()}
    (base / "step7_checks.json").write_text(json.dumps(report, indent=2))

    from attacks.plot import plot_episode

    for s in SCENARIOS:
        ep = max(episodes[s], key=lambda e: 0 if e.c is None else np.abs(e.c).max()) if s != "s1" else next(
            e for e in episodes[s] if meter_groups(e, lib.sensors) == "includes a |V| meter")
        labels = lib.labels([ep], z.index, ids)
        plot_episode(ep, result[id(ep)], est, feeder, base, clean, labels, base / f"step7_{s}.png")
    print(json.dumps(report, indent=2))
    return 0 if all(report["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
