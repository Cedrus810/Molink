"""CV bias 的 CPU float64 参考实现(05 §3 钉死形式)。

cv_distance_bias:
    d = |x_i − x_j|(PBC 最小镜像),U = ½·k·(d − d0)²
    F_i = −k·(d − d0)·(x_i − x_j)/d,  F_j = −F_i
    record cv_value = d

cv_contact_bias:
    s(r) = 1/(1 + (r/r0)^p)(p 偶数),C = Σ_{a∈A, b∈B} s(r_ab),U = ½·k·(C − c0)²
    s'(r) = −p·r^(p−1)·r0^p / (r^p + r0^p)²
    F_a = −k·(C − c0)·Σ_b s'(r_ab)·(x_a − x_b)/r_ab,b 侧反号(F = −∇U)
    record cv_value = C
    a == b 的自对跳过(r = 0 处 s 恒为 1、梯度无定义;05 未规定,见
    operators/oracle/__init__.py 的"未确认"注记)。
"""
from __future__ import annotations

import numpy as np

from .geometry import displacement, norm


def cv_distance_energy(x, i, j, k, d0, box=None):
    d = norm(displacement(x[i], x[j], box))
    return 0.5 * k * (d - d0) ** 2


def cv_distance_bias(x, i, j, k, d0, box=None):
    """返回 (energy, forces[N,3], d)。"""
    x = np.asarray(x, dtype=np.float64)
    dv = displacement(x[i], x[j], box)
    d = float(norm(dv))
    energy = 0.5 * k * (d - d0) ** 2
    fi = -k * (d - d0) / d * dv
    forces = np.zeros_like(x)
    forces[i] += fi
    forces[j] -= fi
    return energy, forces, d


def contact_pairs(group_a, group_b):
    a, b = np.meshgrid(np.asarray(group_a, dtype=np.int64),
                       np.asarray(group_b, dtype=np.int64), indexing="ij")
    a, b = a.ravel(), b.ravel()
    keep = a != b
    return a[keep], b[keep]


def cv_contact_energy(x, group_a, group_b, r0, p, k, c0, box=None):
    a, b = contact_pairs(group_a, group_b)
    r = norm(displacement(x[a], x[b], box))
    c = np.sum(1.0 / (1.0 + (r / r0) ** p))
    return 0.5 * k * (c - c0) ** 2


def cv_contact_bias(x, group_a, group_b, r0, p, k, c0, box=None):
    """返回 (energy, forces[N,3], C)。"""
    x = np.asarray(x, dtype=np.float64)
    a, b = contact_pairs(group_a, group_b)
    dv = displacement(x[a], x[b], box)
    r = norm(dv)
    rp = r ** p
    r0p = float(r0) ** p
    c = float(np.sum(r0p / (r0p + rp)))       # = Σ 1/(1+(r/r0)^p)
    energy = 0.5 * k * (c - c0) ** 2
    ds = -p * r ** (p - 1) * r0p / (rp + r0p) ** 2
    fa = (-k * (c - c0) * ds / r)[:, None] * dv
    forces = np.zeros_like(x)
    np.add.at(forces, a, fa)
    np.add.at(forces, b, -fa)
    return energy, forces, c
