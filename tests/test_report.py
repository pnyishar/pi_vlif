import json

import numpy as np
import pandas as pd
import pytest

from sim import report
from sim.report_plots import plot_coverage, plot_rates, plot_sensitivity


def frame(scenario, chi2, tested=None):
    n = len(scenario)
    return pd.DataFrame({"y_scenario": scenario, "chi2_alarm": chi2, "lnr_alarm": [False] * n,
                         "tested": [True] * n if tested is None else tested})


def test_rates_count_only_steps_with_an_estimate():
    rows = report.set_rows(frame([0, 0, 0, 1, 1, 1], [False, True, False, True, True, False],
                                 [True, True, False, True, False, False]), "s1", 3)
    assert [r["scenario"] for r in rows] == ["normal", "S1"]
    assert [(r["steps"], r["estimated_steps"], r["chi2"]) for r in rows] == [(3, 2, 0.5), (3, 1, 1.0)]


@pytest.mark.parametrize("with_gaps", [False, True])
def test_read_set_joins_labels_and_baseline(tmp_path, with_gaps):
    t = pd.date_range("2018-11-02", periods=3, freq="15min")
    for d in ("labels", "baseline_bdd"):
        (tmp_path / d).mkdir()
    pd.DataFrame({"timestamp": t, "y_attack": [0, 1, 1], "y_scenario": [0, 1, 1], "episode_id": [-1, 0, 0]}).to_parquet(tmp_path / "labels/test_a.parquet")
    b = pd.DataFrame({"timestamp": t, "J": 1.0, "chi2_alarm": False, "lnr_alarm": False, "converged": [True, False, True]})
    if with_gaps:
        b["observable"] = [True, True, False]
    b.to_parquet(tmp_path / "baseline_bdd/test_a.parquet")
    # With all readings no convergence is an alarm and counts; with gaps it is a step without a result.
    assert report.read_set(tmp_path, "a")["tested"].tolist() == ([True, False, False] if with_gaps else [True] * 3)
    b["timestamp"] += pd.Timedelta("15min")
    b.to_parquet(tmp_path / "baseline_bdd/test_a.parquet")
    with pytest.raises(report.ReportError):
        report.read_set(tmp_path, "a")


def rates(chi2=0.4, steps=100):
    return pd.DataFrame([{"set": s, "scenario": n, "seed": k, "steps": 200, "estimated_steps": steps, "estimated": steps / 200,
                          "chi2": (chi2 if n == "S1" else 0.01) + 0.01 * k, "lnr": 0.2}
                         for s in ("s1", "s2", "s3", "s4", "s5") for n in ("normal", s.upper()) for k in (0, 1)])


def test_a_difference_from_the_record_is_an_error():
    r = rates()
    recorded = {"bdd_rates": [{"set": s, "scenario": n, "chi2_mean": g["chi2"].mean(), "lnr_mean": 0.2, "estimated": 0.5}
                              for (s, n), g in r.groupby(["set", "scenario"])]}
    data = {"name": "x", "rates": r}
    report.compare_with_record(data, recorded)
    recorded["bdd_rates"][0]["chi2_mean"] += 0.001
    with pytest.raises(report.ReportError):
        report.compare_with_record(data, recorded)


def test_summary_hides_rates_from_too_few_steps():
    full, few = (report.summary_rates({"rates": rates(steps=n)}, 50) for n in (100, 10))
    assert full["chi2_S1"] == pytest.approx(0.405) and full["chi2_stealthy_max"] == pytest.approx(0.015)
    assert np.isnan(few["chi2_S1"]) and few["estimated"] == pytest.approx(0.05)
    shown = report.variant_table(pd.DataFrame([{"variant": "a"} | full, {"variant": "b"} | few]))
    assert shown["chi-square, S1"].tolist() == ["40.5%", "-"]


def test_example_episodes(tmp_path):
    for d in ("labels", "truth"):
        (tmp_path / d).mkdir()
    t = pd.date_range("2018-11-02", periods=9, freq="15min")
    a = pd.DataFrame({"timestamp": t, "p_inj:1": [1.0, 1, 0, 1, 1, 0, 1, 1, 0], "v_mag:2": [0, 0, 0, 0.01, 0.01, 0, -0.03, 0, 0]})
    for s in ("s1", "s2"):
        a.to_parquet(tmp_path / f"truth/attack_{s}_seed0.parquet")
        (tmp_path / f"labels/test_{s}_seed0_episodes.json").write_text(json.dumps([{"start": str(t[i]), "steps": 2} for i in (0, 3, 6)]))
    assert report.example_episode(tmp_path, "s1", 0)[0]["start"] == str(t[3])
    info, part = report.example_episode(tmp_path, "s2", 0)
    assert info["start"] == str(t[6]) and list(part.index) == list(t[6:8])


def test_every_variant_is_in_the_report():
    names = [n for b in ("data_33bus", "data_123bus") for n in report.configs_of(b)]
    assert len(names) == 21 and names.count("base") == 2


def test_summary_figures_are_written(tmp_path):
    rows = []
    for f in ("ieee33", "ieee123"):
        for v, noise, pv, missing, pattern in (("base", 1, 0.4, 0, ""), ("noise_x2", 2, 0.4, 0, ""), ("pv_0", 1, 0, 0, ""),
                                               ("missing_10_random", 1, 0.4, 0.1, "random"), ("missing_10_bursts", 1, 0.4, 0.1, "bursts")):
            rows.append({"feeder": f, "variant": v, "noise": noise, "pv": pv, "missing": missing, "pattern": pattern}
                        | report.summary_rates({"rates": rates()}, 50))
    plot_rates({"ieee33": rates(), "ieee123": rates()}, tmp_path / "a.png")
    plot_sensitivity(pd.DataFrame(rows), tmp_path / "b.png")
    plot_coverage(pd.DataFrame(rows), tmp_path / "c.pdf")
    assert all((tmp_path / n).stat().st_size > 5000 for n in ("a.png", "b.png", "c.pdf"))
