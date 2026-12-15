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


# ---------------------------------------------------------------- cv_torsion_table_bias(ABI 15,2026-12-15)
# U = T(φ1) 或 T(φ1, φ2),T 为周期三次样条(runtime/table_spline.evaluate,OpenMM Continuous{1,2}DFunction 的样条;
# 与 OpenMM 的一致性另由 tests/md/test_torsion_table.py 对 OpenMM 原生表函数核对)。力同 cv_torsion_bias 用复数步长。

def cv_torsion_table_energy(x, atom_sets, shape, coeffs, box=None):
    from ...runtime import table_spline as ts
    phis = [torsion_angle(x, a, box) for a in atom_sets]
    return ts.evaluate(coeffs, shape, phis)


def cv_torsion_table_bias(x, atom_sets, shape, coeffs, box=None):
    """返回 (energy, forces[N,3], φ1)。"""
    x = np.asarray(x, dtype=np.float64)
    e = float(np.real(cv_torsion_table_energy(x, atom_sets, shape, coeffs, box)))
    forces = np.zeros_like(x)
    xc = x.astype(np.complex128)
    for a in sorted({int(v) for s in atom_sets for v in s}):
        for dim in range(3):
            xc[a, dim] += 1j * _CS_H
            forces[a, dim] = -np.imag(cv_torsion_table_energy(xc, atom_sets, shape, coeffs, box)) / _CS_H
            xc[a, dim] -= 1j * _CS_H
    return e, forces, float(torsion_angle(x, atom_sets[0], box))


# ---------------------------------------------------------------- cv_table_bias(ABI 15,2026-12-15 / 16)
# 通用表偏置,按链式法则:F = −Σ_a dT/dt_a · dt_a/ds_a · ∂s_a/∂x。
#   ∂s_a/∂x:二面角 / 距离 / 角度 / 配位数用复数步长(只对该轴的原子);RMSD 用最优转动下的解析梯度(cv_rmsd_value,
#           SVD 不能做复数步长;该式由 tests/md/test_rmsd_bias.py 用有限差分核对)。
#   截断:非周期表的自变量截断到 [clamp_lo, clamp_hi],超出时 dt/ds = 0(physics_contract §5 N1);周期表折回。
#   dT/dt:table_spline.evaluate 对 t 的复数步长。

def _axis_value(x, kind, a, box, extra=None):
    if kind == "torsion":
        return torsion_angle(x, a, box)
    if kind == "distance":
        return norm(displacement(x[a[1]], x[a[0]], box))
    if kind == "angle":
        u, v = displacement(x[a[0]], x[a[1]], box), displacement(x[a[2]], x[a[1]], box)   # 顶点 a[1]
        return _atan2(norm(_cross(u, v)), np.sum(u * v))
    if kind == "coordination":
        A = np.asarray(a)
        B = np.asarray(extra["group_b"])
        ii, jj = np.repeat(A, len(B)), np.tile(B, len(A))
        keep = ii != jj
        r = norm(displacement(x[ii[keep]], x[jj[keep]], box))
        r0p = float(extra["r0"]) ** int(extra["p"])
        return np.sum(r0p / (r0p + r ** int(extra["p"])))
    if kind in ("com_distance", "gyration"):  # 2026-12-16:PBC 下组内链式补全(同 _rmsd_whole,保留复数)
        def whole(g, w):
            X = np.array(x[g])
            if box is not None:
                for i in range(1, len(g)):
                    X[i] = X[i - 1] + displacement(x[g[i]], x[g[i - 1]], box)
            w = np.ones(len(g)) if w is None else np.asarray(w, dtype=np.float64)
            return X, w, (w[:, None] * X).sum(axis=0) / w.sum()

        def center(g, w):
            return whole(g, w)[2]
        if kind == "gyration":  # R_g = sqrt(Σ w_i |X_i − c|² / Σ w_i)
            X, w, c = whole(list(a), extra.get("weights"))
            return np.sqrt(np.sum(w[:, None] * (X - c) ** 2) / w.sum())
        gb = list(extra["group_b"])
        w = extra.get("weights")
        ca = center(list(a), None if w is None else w[:len(a)])
        cb = center(gb, None if w is None else w[len(a):])
        return norm(displacement(cb, ca, box))
    raise ValueError(kind)


def _axis_value_grad(x, ax, box):
    kind, a, _lo, _hi, _clo, _chi, extra = ax
    if kind in ("path_s", "path_z"):  # PLUMED PATHMSD:d_k = 到第 k 帧的 OPTIMAL MSD,∂d_k/∂x_i = (2/m)(x̃_i − R_kᵀ ỹ_ki)
        lam, m = extra["lambda"], len(a)
        d, gk = [], []
        for fr in extra["frames"]:
            msd, xc, yc, R, _ = cv_rmsd_value(x, a, fr, 1, box)
            d.append(msd)
            gk.append((2.0 / m) * (xc - yc @ R))
        d = np.asarray(d)
        dmin = d.min()
        ew = np.exp(-lam * (d - dmin))
        wk = ew / ew.sum()
        if kind == "path_s":
            kk = np.arange(1, len(d) + 1)
            s = float(np.sum(kk * wk))
            c = -lam * wk * (kk - s)
        else:
            s = float(-np.log(ew.sum()) / lam + dmin)
            c = wk
        G = np.zeros_like(x)
        np.add.at(G, a, np.tensordot(c, np.asarray(gk), axes=1))
        return s, G
    if kind == "rmsd":
        s, xc, yc, R, _msd = cv_rmsd_value(x, a, extra["ref"], extra["squared"], box)
        dsdmsd = 1.0 if extra["squared"] else (0.5 / s if s > 0 else 0.0)
        G = np.zeros_like(x)
        np.add.at(G, a, dsdmsd * (2.0 / len(a)) * (xc - yc @ R))
        return s, G
    atoms = sorted(set(a) | set(extra.get("group_b", [])))
    s = float(np.real(_axis_value(x, kind, a, box, extra)))
    G = np.zeros_like(x)
    xc = x.astype(np.complex128)
    for i in atoms:
        for d in range(3):
            xc[i, d] += 1j * _CS_H
            G[i, d] = np.imag(_axis_value(xc, kind, a, box, extra)) / _CS_H
            xc[i, d] -= 1j * _CS_H
    return s, G


def cv_table_bias(x, axes, periodic, shape, coeffs, box=None):
    """axes = lowering.templates.table_axes(params);返回 (energy, forces[N,3], s1)。"""
    from ...runtime import table_spline as ts
    x = np.asarray(x, dtype=np.float64)
    lim = [v for ax in axes for v in ax[2:4]]
    vals, grads, tt, dtds = [], [], [], []
    for ax in axes:
        s, G = _axis_value_grad(x, ax, box)
        clo, chi = ax[4], ax[5]
        if periodic or clo < s < chi:
            t, d = s, 1.0
        else:
            t, d = (clo if s <= clo else chi), 0.0
        vals.append(s)
        grads.append(G)
        tt.append(t)
        dtds.append(d)
    e = float(np.real(ts.evaluate(coeffs, shape, tt, lim, bool(periodic))))
    forces = np.zeros_like(x)
    for k in range(len(axes)):
        if dtds[k] == 0.0:
            continue
        tc = [complex(v) for v in tt]
        tc[k] += 1j * _CS_H
        dT = np.imag(ts.evaluate(coeffs, shape, tc, lim, bool(periodic))) / _CS_H
        forces -= dT * grads[k]
    return e, forces, float(vals[0])


# ---------------------------------------------------------------- cv_rmsd_bias(ABI 15,2026-12-15)
# RMSD:去几何中心,最优真转动用 SVD(Kabsch,oracle/rmsd.py;kernel 用 Horn 四元数,算法不同、不共享代码);
# PBC 时组内按给定次序链式补全(PLUMED makeWhole)。力用最优转动下的解析梯度 dMSD/dx_i = (2/m)(x̃_i − Rᵀỹ_i)
# (SVD 不能做复数步长);该式由 tests/md/test_rmsd_bias.py 用中心有限差分核对。

def _rmsd_whole(x, group, box):
    X = np.array(x[group], dtype=np.float64)
    if box is not None:
        for i in range(1, len(group)):
            X[i] = X[i - 1] + displacement(x[group[i]], x[group[i - 1]], box)
    return X


def cv_rmsd_value(x, group, ref, squared=0, box=None):
    from .rmsd import kabsch_rotation
    X = _rmsd_whole(np.asarray(x, dtype=np.float64), group, box)
    xc, yc = X - X.mean(axis=0), np.asarray(ref, dtype=np.float64) - np.asarray(ref).mean(axis=0)
    R = kabsch_rotation(xc, yc)
    msd = float(np.mean(np.sum((xc @ R.T - yc) ** 2, axis=1)))
    return (msd if squared else float(np.sqrt(msd))), xc, yc, R, msd


def cv_rmsd_bias(x, group, ref, k, at, squared=0, box=None):
    """返回 (energy, forces[N,3], s)。"""
    x = np.asarray(x, dtype=np.float64)
    group = [int(v) for v in group]
    s, xc, yc, R, msd = cv_rmsd_value(x, group, ref, squared, box)
    e = 0.5 * k * (s - at) ** 2
    dsdmsd = 1.0 if squared else (0.5 / s if s > 0 else 0.0)
    g = (2.0 / len(group)) * (xc - yc @ R)          # yc @ R = (Rᵀ ỹ_i) 按行
    forces = np.zeros_like(x)
    np.add.at(forces, group, -k * (s - at) * dsdmsd * g)
    return e, forces, s


# ---------------------------------------------------------------- cv_bias(ABI 15,2026-12-16)
# 通用解析偏置:s 与 ∂s/∂x 同 cv_table_bias 的轴(_axis_value_grad);U 按 openmm-ES physics_contract §2。

def cv_bias(x, ax, func, k, at, exp=2, eps=1.0, offset=0.0, box=None):
    """ax = lowering.templates.table_axes 形式的单轴;返回 (energy, forces[N,3], s)。"""
    x = np.asarray(x, dtype=np.float64)
    s, G = _axis_value_grad(x, ax, box)
    d = s - at
    if ax[0] == "torsion":
        d = float(_wrap_pi(d))
    if func == "harmonic":
        e, dv = 0.5 * k * d * d, k * d
    elif func == "upper_wall":
        u = (d + offset) / eps
        e, dv = (k * u ** exp, k * exp * u ** (exp - 1) / eps) if u > 0 else (0.0, 0.0)
    else:
        u = -(d - offset) / eps
        e, dv = (k * u ** exp, -k * exp * u ** (exp - 1) / eps) if u > 0 else (0.0, 0.0)
    return float(e), -dv * G, float(s)
