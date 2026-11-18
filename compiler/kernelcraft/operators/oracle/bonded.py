"""harmonic_bond 的 CPU float64 参考实现(05 §3 钉死形式)。

    U(r) = ½·k·(r − r0)²
    F_i  = −k·(r − r0)·(x_i − x_j)/r,  F_j = −F_i
    r 为 PBC 最小镜像距离(pbc=true 时)
"""
from __future__ import annotations

import numpy as np

from .geometry import displacement, norm


def _bond_index(bonds):
    return np.asarray(bonds, dtype=np.int64).reshape(-1, 2)


def harmonic_bond_energy(x, bonds, k, r0, box=None):
    """只算能量;接受 complex 坐标(complex-step 测试用)。"""
    b = _bond_index(bonds)
    r = norm(displacement(x[b[:, 0]], x[b[:, 1]], box))
    return np.sum(0.5 * k * (r - r0) ** 2)


def harmonic_bond(x, bonds, k, r0, box=None):
    """返回 (energy, forces[N,3])。"""
    x = np.asarray(x, dtype=np.float64)
    b = _bond_index(bonds)
    d = displacement(x[b[:, 0]], x[b[:, 1]], box)
    r = norm(d)
    energy = float(np.sum(0.5 * k * (r - r0) ** 2))
    fi = (-k * (r - r0) / r)[:, None] * d
    forces = np.zeros_like(x)
    np.add.at(forces, b[:, 0], fi)
    np.add.at(forces, b[:, 1], -fi)
    return energy, forces
