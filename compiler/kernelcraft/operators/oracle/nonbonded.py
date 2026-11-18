"""lj_cutoff 的 CPU float64 参考实现(05 §3 钉死形式;SS-6)。

    U(r) = 4ε·[(σ/r)¹² − (σ/r)⁶]       (r < cutoff,否则 0)
    F_i  = (24ε/r)·[2(σ/r)¹² − (σ/r)⁶]·(x_i − x_j)/r,  F_j = −F_i
    plain truncation:无 shift、无 tail correction;
    对集合 = O(N²) 全部 i<j − 1-2 排除(topology.bonds);PBC 最小镜像。
"""
from __future__ import annotations

import numpy as np

from .geometry import displacement, norm


def lj_pairs(n, bonds=()):
    """全部 i<j 对,去掉 1-2 排除对(键的两端,不分顺序)。"""
    i, j = np.triu_indices(n, k=1)
    b = np.asarray(bonds, dtype=np.int64).reshape(-1, 2)
    if len(b):
        lo = np.minimum(b[:, 0], b[:, 1])
        hi = np.maximum(b[:, 0], b[:, 1])
        keep = ~np.isin(i * n + j, lo * n + hi)
        i, j = i[keep], j[keep]
    return i, j


def lj_cutoff_energy(x, epsilon, sigma, cutoff, bonds=(), box=None):
    """只算能量;接受 complex 坐标(complex-step 测试用)。"""
    i, j = lj_pairs(len(x), bonds)
    r = norm(displacement(x[i], x[j], box))
    r = r[np.real(r) < cutoff]
    sr6 = (sigma / r) ** 6
    return np.sum(4.0 * epsilon * (sr6 * sr6 - sr6))


def lj_cutoff(x, epsilon, sigma, cutoff, bonds=(), box=None):
    """返回 (energy, forces[N,3])。"""
    x = np.asarray(x, dtype=np.float64)
    i, j = lj_pairs(len(x), bonds)
    d = displacement(x[i], x[j], box)
    r = norm(d)
    inside = r < cutoff
    i, j, d, r = i[inside], j[inside], d[inside], r[inside]
    sr6 = (sigma / r) ** 6
    sr12 = sr6 * sr6
    energy = float(np.sum(4.0 * epsilon * (sr12 - sr6)))
    fi = ((24.0 * epsilon / r) * (2.0 * sr12 - sr6) / r)[:, None] * d
    forces = np.zeros_like(x)
    np.add.at(forces, i, fi)
    np.add.at(forces, j, -fi)
    return energy, forces
