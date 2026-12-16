"""Fisher-Rao metric, regularization and whitening (M4, design §5).

Linear family p_theta(x) ∝ exp(-beta [U_0 + theta^T Phi]):  G = beta^2 Cov_theta(Phi),
D_KL(p_theta || p_{theta+dtheta}) = 1/2 dtheta^T G dtheta + O(|dtheta|^3).

Ill-conditioned covariances (design §5): Ledoit-Wolf shrinkage towards a scaled identity and/or a truncated
eigen-subspace. Near-zero-variance directions are dropped from the whitening, never amplified.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def fisher_metric(cov_phi: np.ndarray, beta: float) -> np.ndarray:
    c = np.asarray(cov_phi, float)
    return beta * beta * 0.5 * (c + c.T)


def ledoit_wolf(samples: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) shrinkage of the sample covariance towards mu*I. Returns (Sigma, shrinkage in [0, 1])."""
    x = np.asarray(samples, float)
    n, p = x.shape
    if n < 2:
        raise ValueError("need at least 2 samples")
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / n
    mu = np.trace(s) / p
    d2 = np.sum((s - mu * np.eye(p)) ** 2)
    b2 = sum(np.sum((np.outer(r, r) - s) ** 2) for r in xc) / n**2
    b2 = min(b2, d2)
    lam = 0.0 if d2 == 0 else b2 / d2
    return lam * mu * np.eye(p) + (1 - lam) * s, float(lam)


@dataclass(frozen=True)
class Whitening:
    """Psi = Lambda^{-1/2} Q^T (Phi - mean) on the retained eigen-subspace (design §5)."""

    mean: np.ndarray
    Q: np.ndarray  # (p, r) retained eigenvectors
    lam: np.ndarray  # (r,) retained eigenvalues
    dropped: np.ndarray  # eigenvalues dropped as numerically zero / below the floor

    def apply(self, phi: np.ndarray) -> np.ndarray:
        return (np.asarray(phi, float) - self.mean) @ self.Q / np.sqrt(self.lam)

    @property
    def rank(self) -> int:
        return int(self.lam.size)


def whitening(cov: np.ndarray, mean: np.ndarray, rel_floor: float | None = None) -> Whitening:
    """Eigen-whitening on the subspace with eigenvalue > rel_floor * max eigenvalue.

    rel_floor default: p * eps_machine (the numerical rank criterion of numpy.linalg.matrix_rank), so only
    directions indistinguishable from roundoff are dropped; a larger floor is the caller's decision.
    """
    c = 0.5 * (np.asarray(cov, float) + np.asarray(cov, float).T)
    w, v = np.linalg.eigh(c)
    p = c.shape[0]
    if rel_floor is None:
        rel_floor = p * np.finfo(float).eps
    top = max(w.max(), 0.0)
    keep = w > rel_floor * top if top > 0 else np.zeros(p, bool)
    return Whitening(np.asarray(mean, float), v[:, keep], w[keep], w[~keep])


def pinv_on_subspace(g: np.ndarray, rel_floor: float | None = None) -> np.ndarray:
    """Moore-Penrose inverse of a symmetric PSD matrix on its numerically non-zero eigen-subspace."""
    g = 0.5 * (np.asarray(g, float) + np.asarray(g, float).T)
    w, v = np.linalg.eigh(g)
    p = g.shape[0]
    if rel_floor is None:
        rel_floor = p * np.finfo(float).eps
    top = max(w.max(), 0.0)
    keep = w > rel_floor * top if top > 0 else np.zeros(p, bool)
    return (v[:, keep] / w[keep]) @ v[:, keep].T


def local_kl(g: np.ndarray, dtheta: np.ndarray) -> float:
    d = np.asarray(dtheta, float)
    return 0.5 * float(d @ g @ d)
