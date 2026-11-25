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


# ---------------------------------------------------------------- cv_torsion_bias(M-D 第二段,2026-11-23)
# openmm-ES physics_contract §1 / §1.6 / §2:φ ∈ (−π, π],PLUMED TORSION 符号;b0 = x1 − x0,b1 = x2 − x1,
# b2 = x3 − x2(各最小镜像),φ = atan2(|b1|·b0·(b1×b2), (b0×b1)·(b1×b2))。
# func none:s = φ,d = wrap(s − at);cos / sin:s = c·f(n(φ − x0)),d = s − at;U = ½k·d²。
# 力用复数步长求导(complex step,h = 1e-30):F = −Im U(x + i·h·e)/h,没有减法误差,精度接近机器精度,
# 与 CUDA kernel 的解析梯度不共享公式(防"同错")。为此 atan2 按实部分支写成 arctan(numpy 的 arctan2 不收复数),
# 分支只按实部选,在每个分支内解析;wrap 的 floor 只取实部(与 geometry.displacement 的做法相同)。
# 2026-11-23 第一版用中心有限差分(h = 1e-6 nm),近共线构型上截断误差到 3e-4,误差界没有依据,改为 complex step。

_TWO_PI = 2.0 * np.pi
_CS_H = 1e-30


def _wrap_pi(a):
    return a - _TWO_PI * np.floor((np.real(a) + np.pi) / _TWO_PI)


def _atan2(y, x):
    """复数解析的 atan2(按实部选分支;实值时与 np.arctan2 相同,(−π, π])。"""
    yr, xr = float(np.real(y)), float(np.real(x))
    if abs(xr) >= abs(yr):
        if xr > 0:
            return np.arctan(y / x)
        return np.arctan(y / x) + (np.pi if yr >= 0 else -np.pi)
    return (np.pi / 2 if yr > 0 else -np.pi / 2) - np.arctan(x / y)


def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def torsion_angle(x, atoms, box=None):
    i0, i1, i2, i3 = atoms
    b0 = displacement(x[i1], x[i0], box)
    b1 = displacement(x[i2], x[i1], box)
    b2 = displacement(x[i3], x[i2], box)
    n1, n2 = _cross(b0, b1), _cross(b1, b2)
    phi = _atan2(norm(b1) * np.sum(b0 * n2), np.sum(n1 * n2))
    return float(phi) if np.isrealobj(x) else phi


def cv_torsion_value(x, atoms, func, n, x0, c, box=None):
    phi = torsion_angle(x, atoms, box)
    if func == "none":
        return phi
    arg = n * (phi - x0)
    return c * (np.cos(arg) if func == "cos" else np.sin(arg))


def cv_torsion_energy(x, atoms, func, n, x0, c, k, at, box=None):
    s = cv_torsion_value(x, atoms, func, n, x0, c, box)
    d = _wrap_pi(s - at) if func == "none" else s - at
    return 0.5 * k * d * d


def cv_torsion_bias(x, atoms, func, n, x0, c, k, at, box=None):
    """返回 (energy, forces[N,3], s)。"""
    x = np.asarray(x, dtype=np.float64)
    e = float(cv_torsion_energy(x, atoms, func, n, x0, c, k, at, box))
    forces = np.zeros_like(x)
    xc = x.astype(np.complex128)
    for a in set(int(v) for v in atoms):
        for dim in range(3):
            xc[a, dim] += 1j * _CS_H
            forces[a, dim] = -np.imag(cv_torsion_energy(xc, atoms, func, n, x0, c, k, at, box)) / _CS_H
            xc[a, dim] -= 1j * _CS_H
    return e, forces, float(cv_torsion_value(x, atoms, func, n, x0, c, box))
