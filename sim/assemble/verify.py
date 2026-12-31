"""Check the finished dataset from the files on disk and write its README.

    python -m sim.assemble.verify data_33bus
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2

from sim.assemble.admittance import load_admittances, setting_file
from sim.assemble.splits import TEST_SETS
from sim.config import Config, interim_dir, load_config, processed_dir


def verify(cfg: Config, acfg: Config) -> int:
    name = cfg.require("feeder.name")
    out, base = processed_dir(cfg), interim_dir(cfg)
    meta = json.loads((out / "meta.json").read_text())
    ids = [m["id"] for m in meta["measurements"]]
    clean = pd.read_parquet(base / "measurements" / "z.parquet")
    c = cfg.require("splits.test_sets")
    low, high = c["attacked_fraction_range"]
    limit = acfg.require("common.compromised_threshold")
    step = pd.Timedelta(minutes=cfg.require("profiles.resolution_minutes"))
    ok = {k: True for k in (
        "same_columns_everywhere", "nan_only_where_masked", "no_attack_in_train_or_val", "regular_time_steps",
        "one_day_gap_between_splits", "test_sets_share_time_steps", "attack_adds_to_clean_readings",
        "labels_match_injections", "pmu_never_compromised", "episode_gaps_respected",
        "attacked_share_in_range", "truth_aligned",
        "virtual_never_compromised", "admittances_reproduce_the_truth")}
    virtual = np.array([m["device"] == "virtual" for m in meta["measurements"]])
    wanted_share = cfg.require("measurement.missing_fraction")
    base_set = processed_dir(cfg, base=True)
    if wanted_share:
        ok |= {k: True for k in ("missing_share_as_configured", "virtual_never_missing", "same_attacks_as_base",
                                  "no_wrong_solution_on_normal_steps")}
        least_likely = load_config("observability").require("min_clean_probability")
        real = [f"missing:{m['id']}" for m in meta["measurements"] if m["device"] != "virtual"]
        exact = [f"missing:{m['id']}" for m in meta["measurements"] if m["device"] == "virtual"]
    want = ["timestamp", *ids, *[f"missing:{i}" for i in ids]]

    def fail(check, condition):
        ok[check] = ok[check] and bool(condition)

    def common(frame):
        fail("same_columns_everywhere", list(frame.columns) == want)
        fail("nan_only_where_masked", (frame[ids].isna().to_numpy() == frame[want[-len(ids):]].to_numpy()).all())
        fail("regular_time_steps", (frame["timestamp"].diff().iloc[1:] == step).all())
        if wanted_share:
            fail("missing_share_as_configured", abs(frame[real].to_numpy().mean() - wanted_share) < 0.01)
            fail("virtual_never_missing", not frame[exact].to_numpy().any())

    counts, spans = [], {}
    for split in ("train", "val"):
        f = pd.read_parquet(out / f"{split}.parquet")
        common(f)
        seen = f[ids].to_numpy()
        ref = clean.loc[f["timestamp"], ids].to_numpy()
        fail("no_attack_in_train_or_val", ((seen == ref) | np.isnan(seen)).all())
        spans[split] = (f["timestamp"].iloc[0], f["timestamp"].iloc[-1])
        counts.append({"set": split, "seeds": 1, "steps": len(f), "normal": len(f), "attacked": 0, "episodes": 0})
    bdd_rows, times = [], None
    for kind in TEST_SETS:
        per_seed = []
        for k in range(c["n_seeds"]):
            tag = f"{kind}_seed{k}"
            f = pd.read_parquet(out / f"test_{tag}.parquet")
            y = pd.read_parquet(out / "labels" / f"test_{tag}.parquet")
            a = pd.read_parquet(out / "truth" / f"attack_{tag}.parquet")[ids].to_numpy()
            b = pd.read_parquet(out / "baseline_bdd" / f"test_{tag}.parquet")
            eps = json.loads((out / "labels" / f"test_{tag}_episodes.json").read_text())
            common(f)
            times = f["timestamp"] if times is None else times
            fail("test_sets_share_time_steps", all(x["timestamp"].equals(times) for x in (f, y, b)))
            seen = f[ids].to_numpy()
            fail("attack_adds_to_clean_readings",
                 np.allclose(seen, np.where(np.isnan(seen), np.nan, clean.loc[times, ids].to_numpy() + a),
                             atol=1e-15, rtol=0, equal_nan=True))
            hit = np.abs(a) > limit
            arrived = hit & ~np.isnan(seen)
            if wanted_share:
                same = (base_set / "labels" / f"test_{tag}_episodes.json").read_text()
                fail("same_attacks_as_base", json.loads(same) == eps and np.array_equal(
                    pd.read_parquet(base_set / "truth" / f"attack_{tag}.parquet")[ids].to_numpy(), a))
            y_meas = y[[f"y_meas:{i}" for i in ids]].to_numpy()
            on = y["y_attack"].to_numpy() == 1
            y_bus = y.filter(like="y_bus:").to_numpy()
            fail("labels_match_injections", (arrived == y_meas).all() and (hit.any(axis=1) == on).all()
                 and (y_bus.any(axis=1) == on).all() and ((y["y_scenario"] > 0) == on).all()
                 and ((y["y_stage"] > 0) == on).all() and (y["episode_id"][on] >= 0).all())
            fail("pmu_never_compromised", not hit[:, [i.startswith("pmu") for i in ids]].any())
            fail("virtual_never_compromised", not a[:, virtual].any())
            start = pd.to_datetime([e["start"] for e in eps])
            end = start + step * np.array([e["steps"] for e in eps])
            fail("episode_gaps_respected", (start[1:] - end[:-1] >= pd.Timedelta(hours=c["min_gap_hours"][kind])).all())
            fail("attacked_share_in_range", low <= on.mean() <= high)
            per_seed.append({"attacked": int(on.sum()), "episodes": len(eps),
                             "hidden": float((~arrived.any(axis=1))[on].mean())})
            tested = (b["observable"] & b["converged"]).to_numpy() if wanted_share else np.ones(len(b), bool)
            if wanted_share:
                calm = b[tested & ~on]
                fail("no_wrong_solution_on_normal_steps", (chi2.sf(calm["J"], calm["dof"]) >= least_likely).all())

            def rates_of(m):
                """Alarm rates over the steps with an estimate."""
                m, n = m & tested, int(m.sum())
                return {"steps": n, "estimated": m.sum() / n,
                        "chi2": b["chi2_alarm"][m].mean(), "lnr": b["lnr_alarm"][m].mean()}
            for s in np.unique(y["y_scenario"][on]):
                m = (y["y_scenario"] == s).to_numpy()
                bdd_rows.append({"set": kind, "scenario": f"S{s}", "seed": k} | rates_of(m))
            bdd_rows.append({"set": kind, "scenario": "normal", "seed": k} | rates_of(~on))
        att = np.array([p["attacked"] for p in per_seed])
        counts.append({"set": f"test_{kind}", "seeds": len(per_seed), "steps": len(times),
                       "normal": f"{(len(times) - att).mean():.0f} ± {att.std(ddof=1):.0f}",
                       "attacked": f"{att.mean():.0f} ± {att.std(ddof=1):.0f}",
                       "episodes": f"{np.mean([p['episodes'] for p in per_seed]):.1f}",
                       "share": f"{att.mean() / len(times):.1%}"}
                      | ({"attacked steps with no falsified reading left":
                          f"{np.mean([p['hidden'] for p in per_seed]):.1%}"} if wanted_share else {}))
    spans["test"] = (times.iloc[0], times.iloc[-1])
    gap = pd.Timedelta(days=cfg.require("splits.gap_days"))
    fail("one_day_gap_between_splits", all(spans[b][0] - spans[a][1] > gap for a, b in (("train", "val"), ("val", "test"))))
    for split, span in spans.items():
        for kind in ("state", "measurements"):
            t = pd.read_parquet(out / "truth" / f"{kind}_{split}.parquet", columns=["timestamp"])["timestamp"]
            fail("truth_aligned", (t.iloc[0], t.iloc[-1]) == span)

    for split in spans:
        fail("admittances_reproduce_the_truth", _physics_error(out, meta, split, cfg) < cfg.require("powerflow.max_abs_mismatch_pu"))

    table = pd.DataFrame(counts).fillna("0.0%")
    bdd = pd.DataFrame(bdd_rows)
    rates = bdd.groupby(["set", "scenario"])[["chi2", "lnr", "estimated"]].agg(["mean", "std"])
    report = {"feeder": name, "checks": ok, "spans": {k: [str(t) for t in v] for k, v in spans.items()},
              "counts": counts, "git": meta["git"],
              "bdd_rates": [{"set": s, "scenario": n, "chi2_mean": r["chi2"]["mean"], "chi2_std": r["chi2"]["std"],
                             "lnr_mean": r["lnr"]["mean"], "lnr_std": r["lnr"]["std"],
                             "estimated": r["estimated"]["mean"]} for (s, n), r in rates.iterrows()]}
    (base / "step8_checks.json").write_text(json.dumps(report, indent=2))
    write_readme(out, base, meta, report, table, rates)
    print(json.dumps(ok, indent=1))
    print(json.dumps(report["spans"]))
    print(table.to_string(index=False))
    print((rates * 100).round(2).to_string())
    return 0 if all(ok.values()) else 1


def _physics_error(out, meta, split: str, cfg: Config, n_steps: int = 300) -> float:
    """Largest error of injections and flows from the true voltages and Y.npz, using only files
    of the dataset, against the noise-free readings. Checks evenly spaced steps."""
    state = pd.read_parquet(out / "truth" / f"state_{split}.parquet")
    pick = np.unique(np.linspace(0, len(state) - 1, n_steps).astype(int))
    state = state.iloc[pick]
    z = pd.read_parquet(out / "truth" / f"measurements_{split}.parquet").iloc[pick]
    nodes = [n["id"] for n in meta["nodes"]]
    v = state[[f"vm:{n}" for n in nodes]].to_numpy() * np.exp(1j * state[[f"va:{n}" for n in nodes]].to_numpy())
    index = np.zeros(len(pick), dtype=int)
    columns = meta.get("setting_columns", [f"tap:{r}" for r in meta.get("regulators") or []])
    if columns:
        taps = pd.read_parquet(out / setting_file(columns, split)).iloc[pick]
        if not taps["timestamp"].equals(state["timestamp"]):
            return np.inf
        index = taps["y_index"].to_numpy()
        with np.load(out / "Y.npz") as f:
            if (f["tap_configurations"][index] != taps[columns].to_numpy()).any():
                return np.inf
    edges = [e for e in json.loads((out / "topology.json").read_text())["edges"] if e["in_service"]]
    start = [nodes.index(e["from"]) for e in edges]
    row = {"inj": {n: i for i, n in enumerate(nodes)}, "flow": {e["id"]: i for i, e in enumerate(edges)}}
    worst = 0.0
    for k in np.unique(index):
        at = np.flatnonzero(index == k)
        ybus, yf = load_admittances(out / "Y.npz", int(k))
        s = {"inj": v[at] * np.conj((ybus @ v[at].T).T), "flow": v[at][:, start] * np.conj((yf @ v[at].T).T)}
        for m in meta["measurements"]:
            part, _, kind = m["type"].partition("_")
            if part in ("p", "q") and kind in s:
                got = s[kind][:, row[kind][m["id"].split(":", 1)[1]]]
                worst = max(worst, np.abs((got.real if part == "p" else got.imag) - z[m["id"]].to_numpy()[at]).max())
    return float(worst)


def _markdown(frame: pd.DataFrame) -> str:
    rows = [list(map(str, frame.columns)), ["---"] * frame.shape[1], *frame.astype(str).values.tolist()]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def write_readme(out, base, meta, report, counts, rates) -> None:
    checks = {n: json.loads((base / f"step{n}_checks.json").read_text()) for n in (3, 4, 5, 6)}
    cfg, acfg = meta["config"], meta["attack_config"]
    mb = meta["measurements"]
    spans = report["spans"]
    gaps = cfg["measurement"]["missing_fraction"]

    def share(r):
        return "-" if np.isnan(r["mean"]) else f"{r['mean']:.1%} ± {r['std']:.1%}"

    bdd = pd.DataFrame([{"test set": s, "steps": n}
                        | ({"steps with an estimate": f"{r['estimated']['mean']:.1%}"} if gaps else {})
                        | {"chi-square alarms": share(r["chi2"]),
                         "LNR alarms": share(r["lnr"])} for (s, n), r in rates.iterrows()])
    noise = pd.DataFrame([{"quantity": k, "value": v} for k, v in cfg["measurement"]["noise"].items()])
    fractions = pd.DataFrame([
        {"scenario": "S1 random meters", "parameters": f"error {acfg['s1_random']['epsilon_abs']} of the reading, {acfg['s1_random']['n_meters']} meters, {acfg['s1_random']['duration']} steps"},
        {"scenario": "S2 stealthy single step", "parameters": f"false load {acfg['s2_single_step']['load_fraction']}, {acfg['s2_single_step']['n_targets']} buses, {acfg['s2_single_step']['duration']} steps"},
        {"scenario": "S3 slow ramp", "parameters": f"false load up to {acfg['s3_ramp']['load_fraction']}, {acfg['s3_ramp']['n_targets']} buses, ramp of {acfg['s3_ramp']['ramp_steps']} steps, then {acfg['s3_ramp']['hold_steps']} steps held"},
        {"scenario": "S4 coordinated", "parameters": f"false load {acfg['s4_coordinated']['load_fraction']}, {acfg['s4_coordinated']['n_targets']} connected buses, {acfg['s4_coordinated']['duration']} steps"},
        {"scenario": "S5 campaign", "parameters": f"probe {acfg['s5_campaign']['probe']['load_fraction']}, ramp to {acfg['s5_campaign']['ramp']['load_fraction_end']}, strike {acfg['s5_campaign']['strike']['load_fraction']}, cover-up with probability {acfg['s5_campaign']['cover_up']['enabled_probability']}"}])
    regs = meta.get("regulators") or []
    s5 = checks[5]
    if regs:
        extra_files = """| `taps_<split>.parquet` | Regulator taps per step, known to the operator, and `y_index`: the row of `Y.npz` to use |
| `Y.npz` | Ybus and from-end branch admittances for every tap configuration, in CSR parts with a shared pattern; `ybus_data[y_index]` holds the values. `sim.assemble.admittance.load_admittances` reads it |"""
        names = """
Nodes are bus phases: `47.2` is phase 2 (B) of bus 47. Each phase is a separate reading. Sensors marked
`virtual` in `meta.json` are zero injections at phases without load or PV, not meters."""
        sensors = (f"m = {s5['m']} readings for n = {s5['n']} states (redundancy {s5['redundancy']:.2f}). Of these, "
                   f"{s5['m_metered']} are metered and {s5['m_virtual']} virtual; {s5['m_metered']} metered readings for the "
                   f"{s5['n'] - s5['m_virtual']} states left by the virtual ones give {s5['metered_redundancy']:.2f}.")
        taps = (f"\n- **Regulators:** {len(regs)}, with {checks[4]['n_tap_configurations']} tap configurations in the year. Taps carry over from "
                "step to step. The state estimator knows them.")
        rules = """
Targets are buses: every loaded phase of a target bus changes by the same share. Connected buses have no other
load bus between them. PMU and virtual readings are never changed, and taps keep their true positions. S1 skips
the reactive power of PV-only phases, which is always zero.
"""
        limits = f"""
- Use float64 for h(x): closed switches have almost no impedance, and float32 errors reach 0.2 p.u.
- {len(s5['sigma_at_floor'])} P/Q sensors are so small that the noise floor of {cfg['measurement']['noise']['floor_pu']:g} p.u. applies.
- A stealthy attack changes many readings by far less than their noise; `y_meas` counts them all. Weigh them by
  size with `truth/attack_*.parquet` if you evaluate which readings were attacked.
- Bus 610 and its transformer are left out: no load, and its voltage to ground is undetermined."""
    elif cfg["feeder"].get("switching"):
        event = cfg["feeder"]["switching"]
        extra_files = """| `topology_<split>.parquet` | Topology per step (0 or 1), known to the operator, and `y_index`: the row of `Y.npz` to use |
| `Y.npz` | Ybus and from-end branch admittances of both topologies, in CSR parts with a shared pattern; `ybus_data[y_index]` holds the values. `sim.assemble.admittance.load_admittances` reads it |"""
        sensors = f"m = {s5['m']} readings for n = {s5['n']} states (redundancy {s5['redundancy']:.2f})."
        names = ""
        taps = (f"\n- **Switching:** at {event['time']}, {', '.join(event['close'])} closes and {', '.join(event['open'])} opens. This is normal "
                "operation and is labelled so. The state estimator uses the new Ybus from that step on.")
        rules = ("Connected buses are connected in the topology at the start of the episode. An episode may span the switching.\n")
        limits = """
- The switching falls in the test months, so train and validation data hold only the first topology.
- `topology.json` marks both switched branches as in service; its `switching` entry says which is closed when."""
    else:
        extra_files = ("| `Y.npz` | Ybus and from-end branch admittances in CSR parts: "
                       "`<ybus or yf>_<data, indices, indptr, shape>` |")
        sensors = f"m = {s5['m']} readings for n = {s5['n']} states (redundancy {s5['redundancy']:.2f})."
        names = taps = rules = limits = ""
    lost = observed = ""
    if gaps:
        how = cfg["measurement"]["missing"]
        s8 = json.loads((base / "missing_checks.json").read_text())
        pattern = ("each reading is lost on its own" if how["pattern"] == "random" else
                   f"a device (PMU, line sensor or smart meter) stops for {how['outage_hours'][0]}-{how['outage_hours'][1]} hours and all its readings are lost together")
        lost = (f"\n- **Missing readings:** {gaps:.0%} of all readings, in every split; {pattern}. Attacks were made from the complete "
                "readings, as in the base dataset, and readings were removed afterwards.")
        observed = f"""
The state estimator needs readings that determine every state and leave some redundancy (`observable` in
`baseline_bdd/`): {s8['observable_share']:.1%} of the test steps. It must also converge (`converged`), which fails when a load is known
only through noisy voltage readings: {s8['estimated_share']:.1%} of the steps have an estimate. The others have no test result and
both alarms false. The rates count steps with an estimate only.
Each step starts from the previous estimate. If that ends in a chi-square alarm while readings are missing, the
estimator also starts from its usual starting point and keeps the better fit.
"""
        limits += """
- `y_attack` marks a step as attacked even if every falsified reading was lost; the split table shows how often. `y_meas`
  marks only falsified readings that arrived. `truth/attack_*.parquet` holds the attack before the loss."""
    example = next(m["id"] for m in mb if m["type"] == "v_mag"), next(m["id"] for m in mb if m["type"] == "p_flow")
    kv = f"{', '.join(f'{v:g}' for v in meta['bases']['v_base_kv'])} kV{' line to neutral' if regs else ''}"
    variant = cfg.get("variant")
    title = meta["feeder"] + (f", variant {variant['name']}" if variant else "")
    if gaps:
        knows = "Noise and sigma are those of the base dataset."
    elif variant and variant["name"].startswith("noise"):
        knows = "The state estimator knows the changed noise level: its sigma follows it."
    else:
        knows = "Sigma is recomputed from this variant's own training months, as in the base dataset."
    about = "" if not variant else f"""
**Variant of the base dataset** (`data/processed/{meta['feeder']}`): {', '.join(f'`{k}` = {v}' for k, v in variant['set'].items())}.
Seeds are those of the base dataset, so attack times and draws match it unless a plausibility rule decides
otherwise. {knows} Meant for testing a
model trained on the base data; train and validation files are included for retraining.
"""
    text = f"""# PI-VLIF dataset: {title}
{about}
Simulated smart-meter, line-sensor and PMU readings of a distribution feeder over one year
({cfg['profiles']['year']}, {cfg['profiles']['resolution_minutes']}-minute steps), with false data injection attacks in the test months. Train and
validation data hold normal operation only.

## Files

| File | Content |
|---|---|
| `train.parquet`, `val.parquet` | Readings under normal operation |
| `test_<set>_seed<k>.parquet` | Readings with attacks; sets `s1`-`s5` and `mixed`, seeds 0-{cfg['splits']['test_sets']['n_seeds'] - 1} |
| `labels/` | Ground truth per step (`y_*`, `episode_id`) and the list of episodes. **Evaluation only** |
| `truth/` | True states, noise-free readings and injected values. **Evaluation only** |
| `baseline_bdd/` | State estimator, chi-square and LNR results per step (conventional baseline) |
| `meta.json` | Nodes, sensors with sigma, bases, load/PV assignment, configs, versions, git commit |
{extra_files}
| `topology.json` | Nodes and edges, including open tie lines |

Reading files have a `timestamp`, one column per sensor (such as `{example[0]}`, `{example[1]}`) and a
`missing:<sensor>` flag. A reading is NaN only where its flag is true.{names}

## Conventions

- Power and voltage in p.u. ({meta['bases']['s_base_mva']:g} MVA, {kv}), angles in radians.
- Injection = generation - load, so a load is a negative injection.
- A timestamp marks the start of its interval, in local standard time.

## Splits

| Split | First step | Last step |
|---|---|---|
| train | {spans['train'][0]} | {spans['train'][1]} |
| val | {spans['val'][0]} | {spans['val'][1]} |
| test | {spans['test'][0]} | {spans['test'][1]} |

One day is dropped between splits. Counts are steps, mean ± standard deviation over the seeds.

{_markdown(counts)}

All test sets cover the same period with the same noise. Seeds differ only in attack times and targets,
so their spread does not include the effect of other noise or load years.

## How the data was made

- **Loads and PV:** NREL SMART-DS, `{cfg['profiles']['source']['prefix']}`, {cfg['profiles']['n_residential']} residential, {cfg['profiles']['n_commercial']} commercial and {cfg['profiles']['n_pv']} PV
  profiles. Each bus's annual P and Q peaks equal its nominal case values. Feeder peak load is {checks[3]['load_p']['peak_MW']:.2f} MW and
  installed PV is {checks[3]['installed_pv_MW']:.2f} MW ({cfg['profiles']['pv_penetration']:.0%} of that peak).
- **Power flow:** {checks[4]['n_steps']:,} steps, all converged; voltages {checks[4]['vm_min_pu']:.3f}-{checks[4]['vm_max_pu']:.3f} p.u.
- **Sensors:** {sensors}{taps}{lost}
- **Noise:** Gaussian with one constant sigma per sensor: the fraction below times the sensor's mean
  absolute true value over the training months. PMU angle, floor and virtual sigma are absolute.

{_markdown(noise)}

- **State estimator check:** chi-square false-alarm rate {checks[6]['chi2_false_alarm_rate']:.2%} on {checks[6]['n_steps']:,} normal steps, |V| RMSE {checks[6]['rmse_vm_pu']:.5f} p.u.

## Attacks

S2-S5 are stealthy AC attacks. The attacker changes the apparent load of the target buses, solves the power
flow for the matching state shift c, and injects `a = h(x_hat + c) - h(x_hat)`. False load is a share of each
bus's peak net load in the training months; reactive load follows at the nominal ratio. Ranges are [low, high].

{_markdown(fractions)}

Episodes are redrawn if they push |V| outside {acfg['common']['plausible_v_range_pu']} p.u. or make a bus without PV appear to generate.
{rules}Minimum hours between episodes: {cfg['splits']['test_sets']['min_gap_hours']}.

Labels: `y_attack` 0/1; `y_scenario` 0 normal, 1-5; `y_stage` 0 normal, 1 probe, 2 ramp, 3 strike, 4 cover-up;
`y_bus:*` target buses (S1: location of the tampered meters); `y_meas:*` readings changed by more than {acfg['common']['compromised_threshold']:g} p.u.
Steps of an S5 probe without injection are labelled normal but keep their `episode_id`.

## Conventional bad-data detection

Share of steps with an alarm, mean ± standard deviation over the seeds.
{observed}
{_markdown(bdd)}

## Known limits

- S1 errors on P/Q smart meters are rarely caught by chi-square or LNR, because few sensors cross-check them.
- Nearly all stealthy episodes raise the apparent load. Lowering it would often imply generation without PV.
- Some falsified loads exceed the bus's training peak, most often in S4 and S5 strikes.
- Homes are reused across residential buses, so some bus loads are correlated.
- Commercial loads follow daylight saving time and residential loads appear not to, as in the source data.{limits}

Built from git commit `{meta['git']['commit'][:12]}`{' with uncommitted changes' if meta['git']['uncommitted_changes'] else ''}; config hash `{meta['config_hash'][:12]}`, attack config hash `{meta['attack_config_hash'][:12]}`.
All {len(report['checks'])} dataset checks: {'passed' if all(report['checks'].values()) else 'FAILED: ' + ', '.join(k for k, v in report['checks'].items() if not v)}.
"""
    (out / "README.md").write_text(text)


if __name__ == "__main__":
    raise SystemExit(verify(load_config(sys.argv[1]), load_config("attacks")))
