"""Step 10: every figure, summary table and number for the paper.

    python -m sim.report

Counts and rates are computed again from the dataset files and must agree with what the builds
recorded. Only reads data/interim and data/processed; writes to the folder in configs/report.yaml.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one thread per worker process

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from sim.assemble.splits import TEST_SETS
from sim.config import REPO_ROOT, Config, interim_dir, load_config, processed_dir

BDD_COLUMNS = ("J", "chi2_alarm", "lnr_alarm", "converged", "observable")
STEALTHY = ("S2", "S3", "S4", "S5")


class ReportError(RuntimeError):
    """The stored results do not fit together."""


def configs_of(base: str) -> dict[str, str]:
    """Label -> config name of a base config and all its variants."""
    known = load_config("variants").to_dict()
    return {"base": base} | {v: f"{base}:{v}" for v in known if base in known[v]["configs"]}


def read_set(folder: Path, tag: str) -> pd.DataFrame:
    """Labels and baseline results of one test set, one row per step."""
    y = pd.read_parquet(folder / "labels" / f"test_{tag}.parquet", columns=["timestamp", "y_attack", "y_scenario", "episode_id"])
    b = pd.read_parquet(folder / "baseline_bdd" / f"test_{tag}.parquet")
    if not y["timestamp"].equals(b["timestamp"]):
        raise ReportError(f"{folder.name}: labels and baseline of {tag} cover different steps")
    frame = y.join(b[[c for c in BDD_COLUMNS if c in b]])
    # With all readings there every step has a test result: no convergence raises both alarms.
    frame["tested"] = frame["observable"] & frame["converged"] if "observable" in b else True
    return frame


def set_rows(frame: pd.DataFrame, kind: str, seed: int) -> list[dict]:
    """Alarm rates of one test set: normal steps and each scenario in it."""
    out = []
    for s in np.unique(frame["y_scenario"]):
        part = frame[frame["y_scenario"] == s]
        seen = part[part["tested"]]
        out.append({"set": kind, "scenario": f"S{s}" if s else "normal", "seed": seed, "steps": len(part),
                    "estimated_steps": len(seen), "estimated": len(seen) / len(part),
                    "chi2": seen["chi2_alarm"].mean(), "lnr": seen["lnr_alarm"].mean()})
    return out


def read_dataset(name: str) -> dict:
    """Counts and rates of one dataset, from its files."""
    cfg = load_config(name)
    folder = processed_dir(cfg)
    recorded = json.loads((interim_dir(cfg) / "step8_checks.json").read_text())
    if not all(recorded["checks"].values()):
        raise ReportError(f"{name}: a dataset check failed")
    counts, rates = [], []
    for split in ("train", "val"):
        n = len(pd.read_parquet(folder / f"{split}.parquet", columns=["timestamp"]))
        counts.append({"set": split, "seed": 0, "steps": n, "normal": n, "attacked": 0, "episodes": 0})
    for kind in TEST_SETS:
        for k in range(cfg.require("splits.test_sets.n_seeds")):
            frame = read_set(folder, f"{kind}_seed{k}")
            on = int(frame["y_attack"].sum())
            counts.append({"set": f"test_{kind}", "seed": k, "steps": len(frame), "normal": len(frame) - on,
                           "attacked": on, "episodes": int(frame.loc[frame["y_attack"] == 1, "episode_id"].nunique())})
            rates += set_rows(frame, kind, k)
    data = {"name": name, "cfg": cfg, "folder": folder, "counts": pd.DataFrame(counts), "rates": pd.DataFrame(rates),
            "n_checks": len(recorded["checks"]), "commit": recorded["git"]["commit"]}
    compare_with_record(data, recorded)
    return data


def compare_with_record(data: dict, recorded: dict) -> None:
    """The rates written when the dataset was built must come out again."""
    tol = load_config("report").require("max_rel_difference")
    mean = data["rates"].groupby(["set", "scenario"])[["chi2", "lnr", "estimated"]].mean()
    for r in recorded["bdd_rates"]:
        share = r.get("estimated", 1.0)  # not recorded for the base datasets, which have every reading
        got = mean.loc[(r["set"], r["scenario"])].to_numpy()
        if not np.allclose(got, [r["chi2_mean"], r["lnr_mean"], share], rtol=tol, atol=tol, equal_nan=True):
            raise ReportError(f"{data['name']}: rates of {r['set']}/{r['scenario']} differ from the recorded ones")
    if len(mean) != len(recorded["bdd_rates"]):
        raise ReportError(f"{data['name']}: other scenarios than recorded")


def pm(values: pd.Series, digits: int = 1, scale: float = 100, unit: str = "%") -> str:
    """mean ± standard deviation over the seeds."""
    return f"{scale * values.mean():.{digits}f}{unit} ± {scale * values.std(ddof=1):.{digits}f}{unit}"


def split_table(data: dict) -> pd.DataFrame:
    rows = []
    for name, g in data["counts"].groupby("set", sort=False):
        many = len(g) > 1
        rows.append({"set": name, "seeds": len(g), "steps per seed": int(g["steps"].iloc[0]),
                     "normal": pm(g["normal"], 0, 1, "") if many else int(g["normal"].iloc[0]),
                     "attacked": pm(g["attacked"], 0, 1, "") if many else int(g["attacked"].iloc[0]),
                     "attacked share": f"{g['attacked'].sum() / g['steps'].sum():.1%}",
                     "episodes": f"{g['episodes'].mean():.1f}"})
    return pd.DataFrame(rows)


def rate_table(data: dict) -> pd.DataFrame:
    return pd.DataFrame([{"set": s, "kind of step": n, "steps per seed": f"{g['steps'].mean():.0f}",
                          "chi-square alarms": pm(g["chi2"]), "LNR alarms": pm(g["lnr"])}
                         for (s, n), g in data["rates"].groupby(["set", "scenario"])])


def summary_rates(data: dict, min_steps: int) -> dict:
    """Numbers of one dataset for comparisons between variants; NaN where too few steps have an estimate."""
    r = data["rates"][data["rates"]["set"] != "mixed"]
    normal, s1 = r[r["scenario"] == "normal"], r[r["scenario"] == "S1"]
    enough = s1["estimated_steps"].mean() >= min_steps
    stealthy = r[r["scenario"].isin(STEALTHY)].groupby("scenario")[["chi2", "lnr"]].mean()
    nothing = float("nan")
    every = data["rates"].groupby(["set", "seed"])[["steps", "estimated_steps"]].sum()
    out = {"estimated": (every["estimated_steps"] / every["steps"]).mean()}
    for test in ("chi2", "lnr"):
        out |= {f"{test}_false_alarms": normal[test].mean() if enough else nothing,
                f"{test}_S1": s1[test].mean() if enough else nothing, f"{test}_S1_std": s1[test].std(ddof=1) if enough else nothing,
                f"{test}_stealthy_min": stealthy[test].min() if enough else nothing,
                f"{test}_stealthy_max": stealthy[test].max() if enough else nothing}
    return out


def variant_table(summary: pd.DataFrame) -> pd.DataFrame:
    def pct(v, digits=1):
        return "-" if np.isnan(v) else f"{v:.{digits}%}"

    return pd.DataFrame([{
        "dataset": r["variant"], "steps with an estimate": pct(r["estimated"]),
        "chi-square false alarms": pct(r["chi2_false_alarms"], 2), "chi-square, S1": pct(r["chi2_S1"]),
        "chi-square, S2-S5": "-" if np.isnan(r["chi2_stealthy_min"]) else f"{r['chi2_stealthy_min']:.1%} to {r['chi2_stealthy_max']:.1%}",
        "LNR false alarms": pct(r["lnr_false_alarms"]), "LNR, S1": pct(r["lnr_S1"]),
        "LNR, S2-S5": "-" if np.isnan(r["lnr_stealthy_min"]) else f"{r['lnr_stealthy_min']:.1%} to {r['lnr_stealthy_max']:.1%}",
    } for _, r in summary.iterrows()])


def system_table(bases: dict[str, dict]) -> pd.DataFrame:
    """One column per feeder: size, measurements, operation and estimator accuracy."""
    columns = {}
    for data in bases.values():
        cfg, folder = data["cfg"], data["folder"]
        c = {k: json.loads((interim_dir(cfg) / f"step{k}_checks.json").read_text()) for k in (3, 4, 5, 6)}
        meta = json.loads((folder / "meta.json").read_text())
        m, virtual = len(meta["measurements"]), sum(s["device"] == "virtual" for s in meta["measurements"])
        n = _n_states(meta)
        if (m, n) != (c[5]["m"], c[5]["n"]):
            raise ReportError(f"{data['name']}: m or n differs from Step 5")
        columns[cfg.require("feeder.name")] = {
            "Nodes": len(meta["nodes"]), "States n": n, "Measurements m": m, "of which metered": m - virtual,
            "of which virtual (zero injection)": virtual, "Redundancy m/n": f"{m / n:.2f}",
            "Metered redundancy": f"{(m - virtual) / (n - virtual):.2f}", "Degrees of freedom": m - n,
            "Time steps in the year": f"{c[4]['n_steps']:,}", "Failed power flows": len(c[4]["failed_steps"]),
            "Peak load (MW)": f"{c[3]['load_p']['peak_MW']:.2f}", "Installed PV (MW)": f"{c[3]['installed_pv_MW']:.2f}",
            "PV share of load energy": f"{c[3]['pv_energy_share']:.1%}",
            "Voltage range (p.u.)": f"{c[4]['vm_min_pu']:.3f} to {c[4]['vm_max_pu']:.3f}",
            "Steps outside the voltage band": c[4]["steps_outside_band"],
            "Losses, share of load energy": f"{c[4]['loss_energy_share_of_load']:.1%}",
            "Regulator tap configurations": c[4].get("n_tap_configurations", "-") if meta.get("regulators") else "-",
            "Estimator check: normal steps": f"{c[6]['n_steps']:,}",
            "Estimator check: converged": f"{c[6]['convergence_rate']:.1%}",
            "RMSE of |V| (p.u.)": f"{c[6]['rmse_vm_pu']:.5f}", "RMSE of angles (rad)": f"{c[6]['rmse_va_rad']:.5f}",
            "Mean J (expected: degrees of freedom)": f"{c[6]['J_mean']:.1f}",
            "Chi-square false alarms": f"{c[6]['chi2_false_alarm_rate']:.2%}", "LNR false alarms": f"{c[6]['lnr_false_alarm_rate']:.1%}",
        }
    return pd.DataFrame(columns).rename_axis("quantity").reset_index()


def _n_states(meta: dict) -> int:
    """Angles of all nodes but the reference, and |V| of all nodes (or all but the reference)."""
    return 2 * len(meta["nodes"]) - (1 if meta["state"]["ref_vm_in_state"] else 2)


def example_episode(folder: Path, kind: str, seed: int) -> tuple[dict, pd.DataFrame]:
    """An episode of a test set and its injected values. S1: the first with a |V| meter. Others:
    the one with the largest false change of a |V| reading."""
    tag = f"{kind}_seed{seed}"
    episodes = json.loads((folder / "labels" / f"test_{tag}_episodes.json").read_text())
    attack = pd.read_parquet(folder / "truth" / f"attack_{tag}.parquet").set_index("timestamp")
    volts = [c for c in attack if c.startswith("v_mag")]
    parts = [attack.iloc[(i := attack.index.get_loc(pd.Timestamp(e["start"]))) : i + e["steps"]] for e in episodes]
    size = [float(p[volts].abs().max().max()) for p in parts]
    k = next(i for i, v in enumerate(size) if v > 0) if kind == "s1" else int(np.argmax(size))
    return episodes[k], parts[k]


def draw_episodes(data: dict, seed: int, tol: float, save) -> None:
    """One example per scenario, taken from the test sets, with the estimator run again on it."""
    from attacks.library import SCENARIOS
    from attacks.plot import plot_episode
    from sim.estimation.check import build_estimator
    from sim.estimation.parallel import estimate_blocks, read_taps
    from sim.feeders import load_feeder

    cfg, folder = data["cfg"], data["folder"]
    base, feeder = interim_dir(cfg), load_feeder(cfg)
    est, ids = build_estimator(feeder, cfg, base)
    clean = pd.read_parquet(base / "estimation" / "clean_test.parquet")
    z = pd.read_parquet(base / "measurements" / "z.parquet")
    taps = read_taps(base)[z.index.isin(clean.index)]
    z = z.loc[clean.index]
    chosen = {s: example_episode(folder, s, seed) for s in SCENARIOS}
    rows = {s: clean.index.get_indexer(a.index) for s, (_, a) in chosen.items()}
    order = sorted(SCENARIOS, key=lambda s: -len(rows[s]))  # keeps the processes evenly loaded
    done = dict(zip(order, estimate_blocks(cfg, base, [z.to_numpy()[rows[s]] + chosen[s][1][ids].to_numpy() for s in order],
                                           [taps[rows[s]] for s in order])))
    node_of = {n.id: i for i, n in enumerate(feeder.nodes)}
    for s, (info, a) in chosen.items():
        tag = f"{s}_seed{seed}"
        stored = pd.read_parquet(folder / "baseline_bdd" / f"test_{tag}.parquet").set_index("timestamp").loc[a.index, "J"].to_numpy()
        on = (a.to_numpy() != 0).any(axis=1)
        if not np.allclose(done[s][0]["J"].to_numpy()[on], stored[on], rtol=tol):
            raise ReportError(f"{data['name']}: J of the example {s} differs from the dataset")
        labels = pd.read_parquet(folder / "labels" / f"test_{tag}.parquet", columns=["timestamp", "y_stage"])
        labels = labels.set_index("timestamp").reindex(clean.index, fill_value=0)
        ep = SimpleNamespace(scenario=s, start=int(rows[s][0]), length=len(a), targets=[np.array([node_of[t] for t in info["target_buses"]])])
        save(f"{feeder.name}_episode_{s}", lambda path, e=ep, r=done[s], y=labels: plot_episode(
            e, r, est.at(taps[0]).h, feeder, base, clean, y, path))


def draw_operation(data: dict, save) -> None:
    from sim.feeders import load_feeder
    from sim.powerflow.plot import plot_voltage_range
    from sim.profiles.plot import plot_weeks

    cfg = data["cfg"]
    base, feeder = interim_dir(cfg), load_feeder(cfg)
    load, pv = (pd.read_parquet(base / f"{k}.parquet") for k in ("load_p", "pv_p"))
    save(f"{feeder.name}_weeks", lambda path: plot_weeks(cfg, feeder, load, pv, path))
    state = pd.read_parquet(base / "truth" / "state.parquet", columns=[f"vm:{n.id}" for n in feeder.nodes])
    save(f"{feeder.name}_voltage", lambda path: plot_voltage_range(cfg, state, path))


def markdown(frame: pd.DataFrame) -> str:
    rows = [list(map(str, frame.columns)), ["---"] * frame.shape[1], *frame.astype(str).values.tolist()]
    return "\n".join("| " + " | ".join(c.replace("|", "\\|") for c in r) + " |" for r in rows)


def main() -> int:
    from sim.report_plots import plot_coverage, plot_rates, plot_sensitivity

    cfg = load_config("report")
    out = REPO_ROOT / cfg.require("output_dir")
    for d in ("tables", "figures"):
        (out / d).mkdir(parents=True, exist_ok=True)
    figures = []

    def save(name: str, draw) -> None:
        for kind in cfg.require("figure_formats"):
            draw(out / "figures" / f"{name}.{kind}")
        figures.append(name)

    text = ["# Numbers for the paper", "",
            "Written by `python -m sim.report`. Values are mean ± standard deviation over the test-set seeds. "
            "The seeds differ in attack times and targets only, not in noise or load."]

    def table(title: str, name: str, frame: pd.DataFrame, note: str = "") -> None:
        frame.to_csv(out / "tables" / f"{name}.csv", index=False)
        text.extend(["", f"## {title}", "", *([note, ""] if note else []), markdown(frame)])

    bases, summaries = {}, []
    for base in cfg.require("feeders"):
        for label, name in configs_of(base).items():
            data = read_dataset(name)
            if label == "base":
                bases[base] = data
            summaries.append({"feeder": data["cfg"].require("feeder.name"), "variant": label, "dataset": name,
                              "noise": data["cfg"].require("measurement.noise").get("scale", 1.0),  # only variants scale it
                              "pv": data["cfg"].require("profiles.pv_penetration"),
                              "missing": data["cfg"].require("measurement.missing_fraction"),
                              "pattern": label.rsplit("_", 1)[-1] if label.startswith("missing") else "",
                              "checks": data["n_checks"], "commit": data["commit"]}
                             | summary_rates(data, cfg.require("min_estimated_steps")))
            print(f"read {name}", file=sys.stderr, flush=True)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "tables" / "all_datasets.csv", index=False)

    table("Test systems", "systems", system_table(bases))
    for data in bases.values():
        f = data["cfg"].require("feeder.name")
        table(f"{f}: samples per split", f"{f}_splits", split_table(data), "Steps are 15 minutes. Every test set covers the same period.")
        table(f"{f}: conventional bad-data detection", f"{f}_bdd", rate_table(data),
              "Share of steps with an alarm. On normal steps this is the false-alarm rate, otherwise the detection rate.")
    for f, part in summary.groupby("feeder", sort=False):
        table(f"{f}: base dataset and variants", f"{f}_variants", variant_table(part),
              f"Rates are averages over the sets s1-s5 and count steps with an estimate only; \"-\" marks fewer than "
              f"{cfg.require('min_estimated_steps')} attacked S1 steps with an estimate per test set. S2-S5 gives the lowest and highest scenario.")

    save("bdd_rates", lambda p: plot_rates({d["cfg"].require("feeder.name"): d["rates"] for d in bases.values()}, p))
    save("sensitivity", lambda p: plot_sensitivity(summary, p))
    save("missing_coverage", lambda p: plot_coverage(summary, p))
    for data in bases.values():
        draw_operation(data, save)
        draw_episodes(data, cfg.require("example_seed"), cfg.require("max_rel_difference"), save)
    text += ["", "## Figures", "", *[f"- `figures/{n}`" for n in figures], "",
             f"The example episodes come from the test sets with seed {cfg.require('example_seed')}: for S1 the first one with a |V| meter, "
             "for S2-S5 the one with the largest false voltage reading, so they show strong cases, not typical ones.", "",
             f"All {int(summary['checks'].sum())} dataset checks of the {len(summary)} datasets passed, and the rates agree with those recorded at build time."]
    (out / "report.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
