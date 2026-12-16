"""M4 (design §5, §6, §6.1): online moments, Fisher metric, response, CCA, natural gradient.

Exact model: U_theta = 1/2 x^T (A + sum_a theta_a M_a) x, Phi_a = 1/2 x^T M_a x, s = 1/2 x^T S x, beta = 1
-> x ~ N(0, Sigma_theta), Sigma_theta = (beta (A + sum theta_a M_a))^-1,
   Cov(1/2 x^T M x, 1/2 x^T N x) = 1/2 tr(M Sigma N Sigma),  <s> = 1/2 tr(S Sigma),
   KL(N(0,S1) || N(0,S2)) = 1/2 [tr(S2^-1 S1) - d + ln det S2 - ln det S1].
"""

from __future__ import annotations

import numpy as np
import pytest

from hdex.geometry.fisher import fisher_metric, ledoit_wolf, local_kl, pinv_on_subspace, whitening
from hdex.optimization.response import cca_directions, natural_gradient_step, response
from hdex.statistics.online import JointMoments, OnlineMoments

BETA = 1.0
rng0 = np.random.default_rng(0)
D = 4
_R = rng0.normal(size=(D, D))
A = _R @ _R.T + D * np.eye(D)
M = [np.diag([1.0, 0.0, 0.0, 0.0]), np.diag([0.0, 1.0, 1.0, 0.0]), 0.5 * (np.outer([1, 1, 0, 1], [1, 1, 0, 1]))]
S = np.diag([0.0, 0.0, 1.0, 1.0])


def sigma(theta):
    return np.linalg.inv(BETA * (A + sum(t * m for t, m in zip(theta, M))))


def cov_q(Mi, Mj, Sig):
    return 0.5 * np.trace(Mi @ Sig @ Mj @ Sig)


def G_exact(theta):
    Sig = sigma(theta)
    return BETA**2 * np.array([[cov_q(Mi, Mj, Sig) for Mj in M] for Mi in M])


def kl(s1, s2):
    d = s1.shape[0]
    return 0.5 * (np.trace(np.linalg.solve(s2, s1)) - d + np.linalg.slogdet(s2)[1] - np.linalg.slogdet(s1)[1])


def test_online_moments_match_batch_and_merge():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(1000, 5)) * [1, 10, 1e3, 1e-3, 1] + 1e6  # large offset: naive formulas lose digits
    ref = np.cov(x - x.mean(axis=0), rowvar=False)  # two-pass on centred data as the reference
    m = OnlineMoments(5)
    for chunk in np.array_split(x, 37):
        m.merge(OnlineMoments.from_batch(chunk))
    np.testing.assert_allclose(m.cov(), ref, rtol=1e-9, atol=1e-9 * np.abs(ref).max())
    m2 = OnlineMoments(5)
    x50 = x[:50]
    for row in x50:
        m2.add(row)
    ref50 = np.cov(x50 - x50.mean(axis=0), rowvar=False)
    # per-sample updates round the running mean at ulp(1e6); error in correlation units is bounded by
    # sqrt(n) * ulp(offset) * (1/s_i + 1/s_j) (measured: ~1e-2 of this bound, 8e-9 absolute)
    s = np.sqrt(np.diag(ref50))
    bound = np.sqrt(50) * np.spacing(1e6) * (1 / s[:, None] + 1 / s[None, :])
    assert np.all(np.abs(m2.cov() - ref50) / np.outer(s, s) <= bound)


def test_fisher_is_local_kl():
    theta = np.array([0.3, -0.2, 0.1])
    G = G_exact(theta)
    rng = np.random.default_rng(2)
    for h in (1e-2, 1e-3):
        for _ in range(5):
            d = h * rng.normal(size=3)
            exact = kl(sigma(theta), sigma(theta + d))
            assert abs(exact / local_kl(G, d) - 1.0) < 30 * h  # O(|d|) relative correction


def test_fisher_from_samples():
    theta = np.array([0.2, 0.0, -0.1])
    rng = np.random.default_rng(3)
    x = rng.multivariate_normal(np.zeros(D), sigma(theta), size=200000)
    phi = np.stack([0.5 * np.einsum("ni,ij,nj->n", x, m, x) for m in M], axis=1)
    mom = OnlineMoments(3)
    for chunk in np.array_split(phi, 20):
        mom.merge(OnlineMoments.from_batch(chunk))
    G = fisher_metric(mom.cov(), BETA)
    Ge = G_exact(theta)
    # sampling error of a (co)variance ~ sqrt(2/n) relative = 0.3 %; 5 % is > 10 sigma
    np.testing.assert_allclose(G, Ge, rtol=0.05, atol=0.05 * np.abs(Ge).max())


def test_response_equals_derivative():
    theta = np.array([0.1, 0.2, -0.3])
    Sig = sigma(theta)
    cov_phi_s = np.array([[cov_q(m, S, Sig)] for m in M])
    r = response(cov_phi_s, BETA)[:, 0]
    h = 1e-6
    for a in range(3):
        e = np.zeros(3)
        e[a] = h
        fd = (0.5 * np.trace(S @ sigma(theta + e)) - 0.5 * np.trace(S @ sigma(theta - e))) / (2 * h)
        assert abs(fd - r[a]) <= 1e-6 * (abs(r[a]) + 1e-3)


def _joint_cov(rho, p_extra=0, seed=4):
    """Phi = P z1 (+ duplicated columns), s = Q z2, corr(z1_i, z2_i) = rho_i, z standard normal."""
    k = len(rho)
    rng = np.random.default_rng(seed)
    Sz = np.eye(2 * k)
    for i, r in enumerate(rho):
        Sz[i, k + i] = Sz[k + i, i] = r
    P = rng.normal(size=(k, k))
    Q = rng.normal(size=(k, k))
    P = np.vstack([P, P[:p_extra]]) if p_extra else P  # duplicated rows: Phi channels linearly dependent
    C = P @ Sz[:k, :k] @ P.T
    B = P @ Sz[:k, k:] @ Q.T
    Dm = Q @ Sz[k:, k:] @ Q.T
    return C, B, Dm


def test_cca_squared_canonical_correlations():
    rho = [0.9, 0.5, 0.1]
    C, B, Dm = _joint_cov(rho)
    res = cca_directions(C, B, Dm)
    np.testing.assert_allclose(res.lam, np.square(rho), atol=1e-10)
    np.testing.assert_allclose(res.W.T @ C @ res.W, np.eye(3), atol=1e-10)


def test_cca_rank_deficient_is_stable():
    rho = [0.8, 0.3]
    C, B, Dm = _joint_cov(rho, p_extra=1)  # 3 Phi channels, rank 2
    assert np.linalg.matrix_rank(C) == 2
    res = cca_directions(C, B, Dm)
    assert res.rank == 2
    assert np.all(res.lam >= -1e-12) and np.all(res.lam <= 1 + 1e-12)
    np.testing.assert_allclose(res.lam, np.square(rho), atol=1e-9)


def test_natural_gradient_step():
    rng = np.random.default_rng(5)
    G = G_exact(np.zeros(3))
    b = rng.normal(size=3)
    eps = 0.1
    d = natural_gradient_step(b, G, eps)
    assert abs(d @ G @ d - eps**2) <= 1e-12
    # optimal: no feasible direction on the Fisher sphere does better
    L = np.linalg.cholesky(G)
    for _ in range(2000):
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        cand = eps * np.linalg.solve(L.T, u)  # cand^T G cand = eps^2
        assert b @ cand >= b @ d - 1e-12


def test_natural_gradient_singular_metric():
    G = np.diag([2.0, 1.0, 0.0])  # third direction has zero variance: never amplified
    d = natural_gradient_step(np.array([1.0, -1.0, 5.0]), G, 0.2)
    assert d[2] == 0.0
    with pytest.raises(ValueError, match="no component"):
        natural_gradient_step(np.array([0.0, 0.0, 1.0]), G, 0.2)


def test_whitening_and_shrinkage():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(500, 3)) @ np.diag([3.0, 1.0, 0.2])
    x = np.hstack([x, x[:, :1]])  # exact duplicate column: rank 3 of 4
    m = OnlineMoments.from_batch(x)
    w = whitening(m.cov(), m.mean)
    assert w.rank == 3 and w.dropped.size == 1
    z = w.apply(x)
    np.testing.assert_allclose(np.cov(z, rowvar=False), np.eye(3), atol=1e-8)
    sig, lam = ledoit_wolf(rng.normal(size=(5, 20)))  # n < p: sample covariance singular
    assert 0 < lam <= 1 and np.linalg.eigvalsh(sig).min() > 0
    np.testing.assert_allclose(pinv_on_subspace(np.diag([4.0, 0.0])), np.diag([0.25, 0.0]))


def test_joint_moments_blocks():
    rng = np.random.default_rng(7)
    phi = rng.normal(size=(300, 3))
    s = phi[:, :2] @ [[1.0], [0.5]] + rng.normal(size=(300, 1))
    jm = JointMoments(3, 1)
    jm.add(phi, s)
    C, B, Dm = jm.blocks()
    full = np.cov(np.hstack([phi, s]), rowvar=False)
    np.testing.assert_allclose(C, full[:3, :3])
    np.testing.assert_allclose(B, full[:3, 3:])
    np.testing.assert_allclose(Dm, full[3:, 3:])
