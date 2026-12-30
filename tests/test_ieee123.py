import numpy as np
import opendssdirect as dss
import pytest

from sim.config import REPO_ROOT, load_config
from sim.feeders import load_feeder
from sim.feeders.check import kcl_errors, run_checks

CFG = load_config("data_123bus")
pytestmark = pytest.mark.skipif(not (REPO_ROOT / CFG.require("feeder.master_dss")).is_file(),
                                reason="the OpenDSS files are not in data/raw")


@pytest.fixture(scope="module")
def f():
    return load_feeder(CFG)


@pytest.fixture(scope="module")
def cases(f):
    rng = np.random.default_rng(0)
    out = []
    for top in (0.3, 0.8, 1.2):
        pv = np.zeros(f.n_nodes)
        pv[[f.node_index(n) for n in ("47.1", "47.2", "47.3", "95.2")]] = 0.01 * rng.random(4)
        scale = rng.uniform(0.1, top, (2, len(f.load_ids)))
        out.append((f.nominal_load_p * scale[0], f.nominal_load_q * scale[1], pv))
    return out


def test_all_step1_checks_pass():
    failed = {k: c for k, c in run_checks(CFG)["checks"].items() if not c["pass"]}
    assert not failed


def test_ybus_and_yf_reproduce_the_solver_at_every_tap(f, cases):
    taps = set()
    for case in cases:
        st = f.solve(*case)
        assert st.converged
        taps.add(st.taps)
        assert max(kcl_errors(f, st)) < 1e-8
    assert len(taps) > 1  # the regulators really moved


def test_ybus_matches_opendss_system_matrix_without_loads(f):
    """Independent route: OpenDSS's own SystemY with loads, PV and source disabled."""
    taps = (3, -2, 1, 0, 5, 2, 4)
    mine = f.ybus(taps).toarray()
    f._set_taps(taps)
    kinds = ("Load", "Generator", "Vsource")
    names = [n for n in dss.Circuit.AllElementNames() if n.split(".")[0] in kinds]
    try:
        for n in names:
            if not n.startswith("Vsource"):
                f._run(f"{n}.enabled=no")
        dss.Solution.BuildYMatrix(2, 0)  # whole matrix, with shunts
        raw = np.asarray(dss.Circuit.SystemY())
        n = f.n_nodes
        y = (raw[::2] + 1j * raw[1::2]).reshape(n, n)
        volts = f.v_base_kv * 1e3
        y = y * np.outer(volts, volts) / (f.s_base_mva * 1e6)
        source = [f.node_index(f"150.{k}") for k in (1, 2, 3)]
        others = np.ones((n, n), bool)
        others[np.ix_(source, source)] = False  # the source impedance stays in SystemY here
        np.testing.assert_allclose(mine[others], y[others], rtol=1e-6, atol=1e-6)
    finally:
        for n in names:
            f._run(f"{n}.enabled=yes")
        f._run("Solve")


def test_injections_follow_the_sign_convention(f, cases):
    p, q, pv = cases[1]
    st = f.solve(p, q, pv)
    load = f.load_ids.index("s1a")                       # constant power, one phase, bus 1.1
    assert st.p_inj[f.node_index("1.1")] == pytest.approx(-p[load], abs=1e-9)
    empty = f.node_index("149.1")
    assert abs(st.p_inj[empty]) < 1e-9
    assert st.p_inj.sum() == pytest.approx(st.p_loss) and st.p_loss > 0


@pytest.mark.parametrize("tap, side", [(0, "normal"), (6, "high"), (-8, "low")])
def test_requested_injections_match_the_solver(f, tap, side):
    """All load types, inside and outside the range where they keep their voltage model."""
    p, q = f.nominal_load_p * 0.5, f.nominal_load_q * 0.5
    pv = np.zeros(f.n_nodes)
    pv[f.node_index("30.2")] = 0.002
    st = f.solve(p, q, pv, (tap,) * 7, hold_taps=True)
    assert {"normal": True, "high": st.vm.max() > 1.06, "low": st.vm.min() < 0.94}[side]
    others = np.setdiff1d(np.arange(f.n_nodes), f.source_nodes)
    wanted = f.requested_injections(p, q, pv, st.vm, st.va)
    np.testing.assert_allclose((st.p_inj + 1j * st.q_inj)[others], wanted[others], atol=1e-9)


def test_result_depends_only_on_the_arguments(f, cases):
    a = f.solve(*cases[2])
    f.solve(*cases[0])
    b = f.solve(*cases[2])
    assert a.taps == b.taps
    np.testing.assert_allclose(a.vm, b.vm, atol=1e-9)


def test_start_and_held_taps(f, cases):
    held = (1, 0, 0, 0, 2, 0, 1)
    assert f.solve(*cases[2], held, hold_taps=True).taps == held
    settled = f.solve(*cases[2]).taps
    assert f.solve(*cases[2], settled).taps == settled  # already inside every band
    with pytest.raises(ValueError):
        f.solve(*cases[2], (1, 2))


def test_dummy_switch_buses_are_removed(f):
    assert not any("open" in n.bus for n in f.nodes)
    ties = [b for b in f.branches if b.is_tie]
    assert len(ties) == 4 and not any(b.in_service for b in ties)
    assert f.nodes[f.slack].id == "150.1" and len(f.nominal_load_p) == 91


def test_bus_610_is_left_out(f):
    assert not any(n.bus == "610" for n in f.nodes)
    assert not any("xfm1" in b.id.lower() for b in f.branches)
    assert f.n_nodes == 271 and len(f.bus_phases()) == 129


def test_bad_inputs(f):
    with pytest.raises(ValueError):
        f.solve(f.nominal_load_p[:-1], f.nominal_load_q, np.zeros(f.n_nodes))
    with pytest.raises(KeyError):
        f.node_index("9.2")
