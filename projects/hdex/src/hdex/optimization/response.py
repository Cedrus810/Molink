"""Equilibrium response, CCA directions and the natural-gradient step (M4, design §6, §6.1).

Response of a slow observable s (no explicit theta dependence):  d<s>/dtheta = -beta Cov(s, Phi).
CCA (design §6.1): B D^{-1} B^T w = lambda C w with C = Cov(Phi), B = Cov(Phi, s), D = Cov(s); on the non-singular
(or correctly truncated) subspace 0 <= lambda <= 1 — squared canonical correlations. Candidate directions only:
a static linear association, not a proof of kinetic acceleration (design §6.1).
Natural-gradient step (design §6): min b^T d s.t. d^T G d <= eps^2  ->  d* = -eps G^+ b / sqrt(b^T G^+ b).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.fisher import pinv_on_subspace


def response(cov_phi_s: np.ndarray, beta: float) -> np.ndarray:
    """d<s_j>/dtheta_alpha = -beta Cov(Phi_alpha, s_j); returns (n_phi, n_s)."""
    return -beta * np.asarray(cov_phi_s, float)


@dataclass(frozen=True)
class CCAResult:
    lam: np.ndarray  # squared canonical correlations, descending
    W: np.ndarray  # (n_phi, k) directions in theta space, normalized w^T C w = 1
    rank: int  # dimension of the retained Phi subspace


def cca_directions(C: np.ndarray, B: np.ndarray, D: np.ndarray, rel_floor: float | None = None) -> CCAResult:
    """Solve B D^{-1} B^T w = lambda C w on the numerically non-singular subspaces of C and D.

    Whitening C = Q L Q^T on its retained subspace turns this into the symmetric eigenproblem
    M = L^{-1/2} Q^T B D^+ B^T Q L^{-1/2}; w = Q L^{-1/2} u.
    """
    C = 0.5 * (np.asarray(C, float) + np.asarray(C, float).T)
    D = 0.5 * (np.asarray(D, float) + np.asarray(D, float).T)
    B = np.asarray(B, float)
    w, v = np.linalg.eigh(C)
    p = C.shape[0]
    floor = (p * np.finfo(float).eps if rel_floor is None else rel_floor) * max(w.max(), 0.0)
    keep = w > floor
    Q, L = v[:, keep], w[keep]
    Dp = pinv_on_subspace(D, rel_floor)
    T = (Q / np.sqrt(L)).T @ B  # (r, n_s)
    M = T @ Dp @ T.T
    lam, U = np.linalg.eigh(0.5 * (M + M.T))
    order = np.argsort(lam)[::-1]
    lam, U = lam[order], U[:, order]
    W = (Q / np.sqrt(L)) @ U
    return CCAResult(lam, W, int(keep.sum()))


def natural_gradient_step(b: np.ndarray, G: np.ndarray, eps: float, rel_floor: float | None = None) -> np.ndarray:
    """d* = -eps G^+ b / sqrt(b^T G^+ b): steepest descent of b^T d inside the Fisher ball d^T G d <= eps^2.
    G^+ on the numerically non-zero subspace (no amplification of near-zero-variance directions, design §5)."""
    b = np.asarray(b, float)
    Gi = pinv_on_subspace(G, rel_floor)
    gb = Gi @ b
    nrm = float(b @ gb)
    if nrm <= 0.0:
        raise ValueError("b has no component in the range of G: no informative descent direction")
    return -eps * gb / np.sqrt(nrm)
