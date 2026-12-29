import networkx as nx
import numpy as np
import pytest

from sim.config import load_config
from sim.feeders import load_feeder
from sim.feeders.check import run_checks
from sim.feeders.ieee33 import paper_to_pp, pp_to_paper


@pytest.fixture(scope="module")
def cfg():
    return load_config("data_33bus")


@pytest.fixture(scope="module")
def feeder(cfg):
    return load_feeder(cfg)


@pytest.fixture
def random_case(feeder):
    rng = np.random.default_rng(0)
    scale = rng.uniform(0.2, 1.2, feeder.n_nodes)
    pv = np.zeros(feeder.n_nodes)
    pv[[feeder.node_index(b) for b in (14, 18, 30)]] = 0.05
    return feeder.nominal_load_p * scale, feeder.nominal_load_q * scale, pv


def line_impedance_pu(feeder):
    z_base = feeder.v_base_kv[0] ** 2 / feeder.s_base_mva
    ln = feeder.net.line[feeder.net.line.in_service]
    return ((ln.r_ohm_per_km + 1j * ln.x_ohm_per_km) * ln.length_km).to_numpy() / z_base


def sweep(feeder, s_inj):
    """Independent backward/forward sweep solver for a radial feeder."""
    z = {frozenset((b.from_node, b.to_node)): zi
         for b, zi in zip(feeder.active_branches, line_impedance_pu(feeder))}
    edges = list(nx.bfs_edges(feeder.graph(), feeder.slack))
    v = np.ones(feeder.n_nodes, complex)
    for _ in range(200):
        current = -np.conj(s_inj / v)
        for parent, child in reversed(edges):
            current[parent] += current[child]
        new = v.copy()
        for parent, child in edges:
            new[child] = new[parent] - z[frozenset((parent, child))] * current[child]
        done = np.abs(new - v).max() < 1e-13
        v = new
        if done:
            return v
    raise AssertionError("sweep did not converge")


def test_all_step1_checks_pass(cfg):
    failed = {k: c for k, c in run_checks(cfg)["checks"].items() if not c["pass"]}
    assert not failed


def test_bus_numbering(feeder):
    assert paper_to_pp(18) == 17 and pp_to_paper(17) == 18
    assert feeder.node_index(1) == feeder.slack == 0
    assert feeder.node_index("33") == 32
    with pytest.raises(KeyError):
        feeder.node_index(0)


def test_matches_independent_solver(feeder, random_case):
    p, q, pv = random_case
    st = feeder.solve(p, q, pv)
    v = sweep(feeder, pv - p - 1j * q)
    np.testing.assert_allclose(st.vm * np.exp(1j * st.va), v, atol=1e-9)


def test_ybus_matches_line_data(feeder):
    y = np.zeros((feeder.n_nodes,) * 2, complex)
    for b, zi in zip(feeder.active_branches, line_impedance_pu(feeder)):
        i, j = b.from_node, b.to_node
        y[i, i] += 1 / zi
        y[j, j] += 1 / zi
        y[i, j] -= 1 / zi
        y[j, i] -= 1 / zi
    np.testing.assert_allclose(feeder.ybus().toarray(), y, rtol=1e-12, atol=1e-9)


def test_yf_direction_matches_line_data(feeder):
    yf = feeder.yf().toarray()
    for row, (b, zi) in enumerate(zip(feeder.active_branches, line_impedance_pu(feeder))):
        assert yf[row, b.from_node] == pytest.approx(1 / zi)
        assert yf[row, b.to_node] == pytest.approx(-1 / zi)


def test_sign_convention_and_power_balance(feeder, random_case):
    p, q, pv = random_case
    st = feeder.solve(p, q, pv)
    ns = np.arange(feeder.n_nodes) != feeder.slack
    np.testing.assert_allclose(st.p_inj[ns], (pv - p)[ns], atol=1e-10)
    np.testing.assert_allclose(st.q_inj[ns], -q[ns], atol=1e-10)
    assert st.p_inj.sum() == pytest.approx(st.p_loss, abs=1e-9)
    assert st.q_inj.sum() == pytest.approx(st.q_loss, abs=1e-9)


def test_solve_does_not_depend_on_history(feeder, random_case):
    first = feeder.solve(*random_case)
    zero = np.zeros(feeder.n_nodes)
    feeder.solve(zero, zero, zero)
    np.testing.assert_array_equal(first.vm, feeder.solve(*random_case).vm)


def test_overload_is_flagged_not_raised(feeder):
    st = feeder.solve(feeder.nominal_load_p * 50, feeder.nominal_load_q * 50, np.zeros(33))
    assert not st.converged
    assert np.isnan(st.vm).all()


@pytest.mark.parametrize("bad", ["shape", "nan", "slack"])
def test_invalid_inputs_are_rejected(feeder, bad):
    p = feeder.nominal_load_p.copy()
    if bad == "shape":
        p = p[:-1]
    elif bad == "nan":
        p[3] = np.nan
    else:
        p[feeder.slack] = 0.1
    with pytest.raises(ValueError):
        feeder.solve(p, feeder.nominal_load_q, np.zeros(feeder.n_nodes))
