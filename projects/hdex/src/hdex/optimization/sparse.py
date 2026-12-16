"""Sparse natural-gradient step with overlapping group sparsity and the physical feasible domain (M5, design §6.2).

    min_d  b^T d + mu * sum_r w_r ||v_r||_2
    s.t.   d = sum_r P_r v_r          (latent group lasso: overlapping groups without double penalty)
           d^T G d <= eps^2           (Fisher trust region)
           theta + d in C             (FeasibleDomain: box + A theta <= b)

Solved as a smooth problem with epigraph variables t_r >= ||v_r|| (SLSQP; small matrices after screening, design
§6.2 "高维候选空间先做稀疏筛选，再用小矩阵求解"). The returned step is made strictly feasible: every constraint set is
convex and contains d = 0 (theta is feasible), so a step that violates a constraint by solver tolerance is shrunk
along the ray towards 0 until it satisfies all of them exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from ..operators.auxiliary import FeasibleDomain


@dataclass(frozen=True)
class ChannelGroup:
    name: str  # e.g. a residue / atom-group name
    channels: tuple[int, ...]  # indices into the active channel vector
    weight: float = 1.0


@dataclass(frozen=True)
class SparseStep:
    d: np.ndarray  # step in theta
    group_norms: dict  # group name -> ||v_r||
    selected: tuple[str, ...]  # groups with a non-negligible latent part
    objective: float  # b^T d
    fisher_length: float  # sqrt(d^T G d)
    shrink: float  # factor applied to reach strict feasibility (1 = none)


def groups_from_channel_keys(active, weight: str = "sqrt") -> list[ChannelGroup]:
    """One group per atom group (e.g. residue set) touching each channel; cross channels belong to both groups
    (overlap). weight "sqrt": w_r = sqrt(|group|) (standard group-lasso scaling)."""
    members: dict[str, list[int]] = {}
    for i, k in enumerate(active):
        for g in k.groups:
            members.setdefault(g, []).append(i)
    out = []
    for g, idx in members.items():
        w = float(np.sqrt(len(idx))) if weight == "sqrt" else 1.0
        out.append(ChannelGroup(g, tuple(idx), w))
    return out


def _violation(d, theta, G, eps, domain):
    v = [float(d @ G @ d) - eps * eps]
    if domain is not None:
        x = theta + d
        v.extend(domain.lower - x)
        v.extend(x - domain.upper)
        if domain.A is not None:
            v.extend(domain.A @ x - domain.b)
    return max(v)


def sparse_natural_step(b: np.ndarray, G: np.ndarray, eps: float, groups: Sequence[ChannelGroup], mu: float,
                        theta: np.ndarray | None = None, domain: FeasibleDomain | None = None,
                        select_tol: float = 1e-8, maxiter: int = 500) -> SparseStep:
    b = np.asarray(b, float)
    G = 0.5 * (np.asarray(G, float) + np.asarray(G, float).T)
    p = b.size
    theta = np.zeros(p) if theta is None else np.asarray(theta, float)
    if domain is not None and not domain.contains(theta):
        raise ValueError("theta itself is outside the feasible domain")
    covered = sorted({i for g in groups for i in g.channels})
    if covered != list(range(p)):
        raise ValueError(f"groups must cover every channel; uncovered {sorted(set(range(p)) - set(covered))}")
    sizes = [len(g.channels) for g in groups]
    offs = np.concatenate([[0], np.cumsum(sizes)])
    nv = int(offs[-1])
    ng = len(groups)

    def unpack(z):
        v, t = z[:nv], z[nv:]
        d = np.zeros(p)
        for r, g in enumerate(groups):
            d[list(g.channels)] += v[offs[r]:offs[r + 1]]
        return v, t, d

    w = np.array([g.weight for g in groups])

    def obj(z):
        _, t, d = unpack(z)
        return float(b @ d + mu * w @ t)

    cons = [{"type": "ineq", "fun": lambda z: eps * eps - float(unpack(z)[2] @ G @ unpack(z)[2])}]
    for r in range(ng):
        cons.append({"type": "ineq", "fun": (lambda z, r=r: z[nv + r] ** 2 - float(np.sum(z[offs[r]:offs[r + 1]] ** 2)))})
    if domain is not None:
        cons.append({"type": "ineq", "fun": lambda z: (theta + unpack(z)[2]) - domain.lower})
        cons.append({"type": "ineq", "fun": lambda z: domain.upper - (theta + unpack(z)[2])})
        if domain.A is not None:
            cons.append({"type": "ineq", "fun": lambda z: domain.b - domain.A @ (theta + unpack(z)[2])})
    bounds = [(None, None)] * nv + [(0.0, None)] * ng
    # start: unpenalized natural-gradient direction split evenly over the groups, scaled inside every constraint
    from .response import natural_gradient_step

    try:
        d0 = 0.5 * natural_gradient_step(b, G, eps)
    except ValueError:
        d0 = np.zeros(p)
    count = np.zeros(p)
    for g in groups:
        count[list(g.channels)] += 1
    z0 = np.zeros(nv + ng)
    for r, g in enumerate(groups):
        z0[offs[r]:offs[r + 1]] = d0[list(g.channels)] / count[list(g.channels)]
        z0[nv + r] = np.linalg.norm(z0[offs[r]:offs[r + 1]]) + 1e-12
    res = minimize(obj, z0, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": maxiter, "ftol": 1e-12})
    v, _, d = unpack(res.x)
    # strict feasibility: shrink along the ray to 0 (all constraint sets convex, contain d = 0)
    # feasible factors form [0, s*]; bisect for the largest exactly-feasible one (solver violations are ~1e-15, so
    # a fixed shrink ratio would cut the step far more than needed)
    shrink = 1.0
    if _violation(d, theta, G, eps, domain) > 0.0:
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if mid in (lo, hi):
                break
            if _violation(mid * d, theta, G, eps, domain) > 0.0:
                hi = mid
            else:
                lo = mid
        shrink = lo
    d = shrink * d
    v = shrink * v
    norms = {g.name: float(np.linalg.norm(v[offs[r]:offs[r + 1]])) for r, g in enumerate(groups)}
    top = max(norms.values()) if norms else 0.0
    selected = tuple(n for n, x in norms.items() if top > 0 and x > select_tol * max(top, 1.0))
    return SparseStep(d, norms, selected, float(b @ d), float(np.sqrt(max(d @ G @ d, 0.0))), shrink)
