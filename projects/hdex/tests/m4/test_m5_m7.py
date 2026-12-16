"""M5 (sparse natural gradient, feasible domain), M6 (branch graph, refine, freeze), M7 analysis (ESS)."""

from __future__ import annotations

import numpy as np
import pytest

from hdex.analysis.ess import edge_acceptance, ess, integrated_time, round_trips
from hdex.ir.channels import ChannelKey as K
from hdex.ir.channels import ChannelKind as CK
from hdex.operators.auxiliary import FeasibleDomain
from hdex.optimization.response import natural_gradient_step
from hdex.optimization.sparse import ChannelGroup, groups_from_channel_keys, sparse_natural_step
from hdex.replica.adaptive import build_branch_graph, fisher_step, freeze, refine

G4 = np.diag([4.0, 2.0, 1.0, 0.5])


def test_sparse_step_mu_zero_is_natural_gradient():
    b = np.array([1.0, -2.0, 0.5, 0.3])
    groups = [ChannelGroup(f"g{i}", (i,)) for i in range(4)]
    st = sparse_natural_step(b, G4, 0.1, groups, mu=0.0)
    ref = natural_gradient_step(b, G4, 0.1)
    np.testing.assert_allclose(st.d, ref, atol=1e-6)
    assert st.fisher_length <= 0.1 + 1e-15


def test_sparse_step_selects_groups():
    b = np.array([2.0, 0.01, 0.0, 1.5])
    groups = [ChannelGroup("A", (0, 1)), ChannelGroup("B", (2,)), ChannelGroup("C", (3,))]
    st = sparse_natural_step(b, G4, 0.2, groups, mu=0.5)
    assert "B" not in st.selected
    assert abs(st.d[2]) < 1e-6


def test_sparse_step_overlap_and_domain_strict():
    b = np.array([-1.0, -1.0, -1.0, -1.0])
    groups = [ChannelGroup("P", (0, 1, 2)), ChannelGroup("L", (2, 3))]  # channel 2 = cross block P-L
    theta = np.zeros(4)
    dom = FeasibleDomain(np.full(4, -0.05), np.full(4, 0.05), A=np.array([[1.0, 1.0, 0.0, 0.0]]), b=np.array([0.06]))
    st = sparse_natural_step(b, G4, 1.0, groups, mu=0.01, theta=theta, domain=dom)
    x = theta + st.d
    assert dom.contains(x)  # strictly feasible (no tolerance)
    assert st.d @ G4 @ st.d <= 1.0


def test_groups_from_channel_keys_overlap():
    active = [K(CK.TORSION, ("P",)), K(CK.ELEC, ("P", "L")), K(CK.LJ_ATTR, ("L", "W"))]
    g = {x.name: x.channels for x in groups_from_channel_keys(active)}
    assert g == {"P": (0, 1), "L": (1, 2), "W": (2,)}


def test_branch_graph_spacing_and_domain():
    G = np.diag([1.0, 4.0])
    dom = FeasibleDomain(np.array([-0.9, -0.9]), np.array([0.9, 0.9]))
    g = build_branch_graph([np.array([1.0, 0.0]), np.array([0.0, -1.0])], G, kappa=0.02, max_per_branch=50, domain=dom)
    th = g.thetas()
    step = fisher_step(np.array([1.0, 0.0]), G, 0.02)
    assert abs(0.5 * step @ G @ step - 0.02) < 1e-15
    assert np.all(np.abs(th) <= 0.9)
    assert g.states[0].is_physical
    for i, j in g.edges:  # chain edges: local KL = kappa
        d = th[j] - th[i]
        assert abs(0.5 * d @ G @ d - 0.02) < 1e-12


def test_refine_insert_delete_and_version():
    G = np.eye(1)
    g = build_branch_graph([np.array([1.0])], G, kappa=0.005, max_per_branch=4)  # 0-1-2-3-4
    acc = {(0, 1): 0.95, (1, 2): 0.95, (2, 3): 0.10, (3, 4): 0.5}
    g2 = refine(g, acc, low=0.2, high=0.9)
    assert g2.graph_version == g.graph_version + 1
    th = sorted(float(s.theta[0]) for s in g2.states)
    old = sorted(float(s.theta[0]) for s in g.states)
    assert old[1] not in th  # node 1 removed (both edges > high)
    assert any(abs(t - 0.5 * (old[2] + old[3])) < 1e-12 for t in th)  # midpoint of (2,3) inserted
    g2.validate()
    fz = freeze(g2, adapt_rounds=1, note="test")
    assert fz.graph is g2


def test_ess_ar1():
    """AR(1) with coefficient a: tau_int = (1 + a) / (2 (1 - a))."""
    rng = np.random.default_rng(0)
    a, n = 0.9, 200000
    x = np.empty(n)
    x[0] = 0.0
    e = rng.normal(size=n)
    for t in range(1, n):
        x[t] = a * x[t - 1] + e[t]
    tau = integrated_time(x)
    exact = (1 + a) / (2 * (1 - a))
    assert abs(tau / exact - 1) < 0.1
    assert abs(ess(x) - n / (2 * exact)) / (n / (2 * exact)) < 0.1


def test_exchange_diagnostics():
    rows = [{"iteration": 0, "i": 0, "j": 1, "delta": 0.1, "accepted": 1},
            {"iteration": 1, "i": 0, "j": 1, "delta": 2.0, "accepted": 0}]
    assert edge_acceptance(rows) == {(0, 1): 0.5}
    hist = np.array([[0, 1], [1, 0], [2, 0], [1, 1], [0, 2]])
    assert list(round_trips(hist, top=2)) == [1, 0]


def test_sparse_requires_cover():
    with pytest.raises(ValueError, match="cover"):
        sparse_natural_step(np.ones(4), G4, 0.1, [ChannelGroup("A", (0, 1))], mu=0.1)


def test_ks_effective_same_and_different():
    from hdex.analysis.ess import ks_two_sample_effective

    rng = np.random.default_rng(1)
    a, b = rng.normal(size=4000), rng.normal(size=5000)
    _, p_same = ks_two_sample_effective(a, b, 4000, 5000)
    _, p_diff = ks_two_sample_effective(a, b + 0.3, 4000, 5000)
    assert p_same > 0.01 and p_diff < 1e-6
