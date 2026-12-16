"""Task 5: exchange statistics on the analytic toy model (NumPy only, no OpenMM).

U_0 = 1/2 k x^2, one channel Phi = 1/2 x^2, states theta_s with k + theta_s > 0, beta = 1.
Every replica is resampled exactly from its current state's Gaussian before each exchange sweep, so samples are
independent across sweeps and the tests below are valid as stated.
Significance level 0.01 (family-wise, Bonferroni over states / edges), fixed seeds.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from hdex.errors import GraphError
from hdex.operators.auxiliary import AuxiliaryState
from hdex.replica import exchange as X
from hdex.replica.graph import ReplicaGraph

ALPHA = 0.01
K_SPRING = 1.0
BETA = 1.0
THETAS = [0.0, 1.0, 3.0, 8.0]
EDGES = [(0, 1), (1, 2), (2, 3), (0, 2)]


def toy_graph(thetas=THETAS, edges=EDGES):
    return ReplicaGraph(tuple(AuxiliaryState(i, [t]) for i, t in enumerate(thetas)), tuple(edges), 1)


def sigma(theta):
    return 1.0 / np.sqrt(BETA * (K_SPRING + theta))


def simulate(graph, n_sweeps, seed):
    rng = np.random.default_rng(seed)
    k = graph.n_states
    th = graph.thetas()[:, 0]
    state_of = np.arange(k)
    x_after = [[] for _ in range(k)]
    attempts = {e: [0, 0] for e in graph.edges}
    for it in range(n_sweeps):
        x = rng.normal(0.0, sigma(th[state_of]))  # exact draw for every replica's current state
        phi = 0.5 * x[:, None] ** 2
        for rec in X.exchange_step(graph, state_of, phi, BETA, rng, it):
            key = (rec.state_i, rec.state_j)
            attempts[key][0] += 1
            attempts[key][1] += int(rec.accepted)
        for r in range(k):
            x_after[state_of[r]].append(x[r])
    return [np.array(v) for v in x_after], attempts, state_of


def analytic_acceptance(ti, tj, n=4001):
    si, sj = sigma(ti), sigma(tj)
    zi = np.linspace(-9, 9, n)
    w = stats.norm.pdf(zi)
    w /= w.sum()
    xi = zi[:, None] * si
    xj = zi[None, :] * sj
    delta = BETA * (ti - tj) * (0.5 * xj**2 - 0.5 * xi**2)
    return float(np.sum(w[:, None] * w[None, :] * np.minimum(1.0, np.exp(-np.clip(delta, -700, 700)))))


def distribution_pvalues(x_after, thetas):
    return [stats.kstest(x, stats.norm(0.0, sigma(t)).cdf).pvalue for x, t in zip(x_after, thetas)]


def test_state_distributions_exact():
    x_after, _, _ = simulate(toy_graph(), 20000, seed=11)
    p = distribution_pvalues(x_after, THETAS)
    assert min(p) > ALPHA / len(THETAS), p


def test_edge_acceptance_matches_analytic():
    _, attempts, _ = simulate(toy_graph(), 20000, seed=12)
    for (i, j), (n, acc) in attempts.items():
        pa = analytic_acceptance(THETAS[i], THETAS[j])
        p = stats.binomtest(acc, n, pa).pvalue
        assert p > ALPHA / len(attempts), ((i, j), acc / n, pa, p)


def test_replica_occupancy_uniform():
    """Final state of replica 0 over 400 independent runs of 100 sweeps: uniform over the K states (chi^2)."""
    g = toy_graph()
    finals = [simulate(g, 100, seed=1000 + s)[2][0] for s in range(400)]
    counts = np.bincount(finals, minlength=g.n_states)
    p = stats.chisquare(counts).pvalue
    assert p > ALPHA, (counts, p)


def test_sign_flip_detected(monkeypatch):
    real = X.log_acceptance
    monkeypatch.setattr(X, "log_acceptance", lambda *a: -real(*a))
    x_after, _, _ = simulate(toy_graph(), 20000, seed=11)
    p = distribution_pvalues(x_after, THETAS)
    assert min(p) < ALPHA / len(THETAS), p


def test_log_acceptance_formula():
    rng = np.random.default_rng(0)
    for _ in range(20):
        ti, tj = rng.normal(size=3), rng.normal(size=3)
        pi_, pj = rng.normal(size=3), rng.normal(size=3)
        u = lambda t, p: float(np.dot(t, p))  # noqa: E731  (U_0 cancels)
        direct = 2.0 * (u(ti, pj) + u(tj, pi_) - u(ti, pi_) - u(tj, pj))
        assert abs(X.log_acceptance(ti, tj, pi_, pj, 2.0) - direct) <= 1e-12 * (1 + abs(direct))


def test_graph_validation():
    toy_graph().validate()
    with pytest.raises(GraphError, match="not connected"):
        toy_graph(edges=[(1, 2), (2, 3)]).validate()
    with pytest.raises(GraphError, match="physical"):
        toy_graph(thetas=[0.5, 1.0]).validate()
    with pytest.raises(GraphError, match="self loop"):
        toy_graph(edges=[(0, 1), (1, 1), (1, 2), (2, 3)]).validate()
    m = toy_graph().matchings()
    for colour in m:
        nodes = [v for e in colour for v in e]
        assert len(nodes) == len(set(nodes))
    assert sorted(e for c in m for e in c) == sorted(EDGES)
