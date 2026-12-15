"""可更新表偏置的样条系数与求值(ABI 15,2026-12-15;docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md §2 第 2 条)。

语义照 openmm-ES physics_contract §5 "Table interpolation":表的力取 OpenMM Continuous{1,2}DFunction 的三次样条
(周期轴用周期样条),系数布局与 openmm-ES 的 ost_geom_bias 表相同(ost_spline_host.cpp 头注释),所以同一张系数表
两个模块都能直接用:
  1D:[y_0..y_{n-1}, y''_0..y''_{n-1}](y'' = SplineFitter::createSpline 的二阶导);[x_i, x_{i+1}] 上
       f = a·y_i + b·y_{i+1} + ((a³ − a)·y''_i + (b³ − b)·y''_{i+1})·h²/6,b = (t − x_i)/h,a = 1 − b。
  2D:(nx−1)(ny−1) 个格子,格子 (i, j) 在 i + (nx−1)·j,每格 16 个系数 c[4a + b],f = Σ c[4a+b]·t^a·u^b,
       t、u 为格内归一化坐标(SplineFitter::create2DSpline 的布局)。
  3D(2026-12-15 晚):格子 (i, j, k) 在 i + (nx−1)(j + (ny−1)k),每格 64 个系数 c[a + 4b + 16q],
       f = Σ c·t^a·u^b·w^q(SplineFitter::create3DSpline 的布局,同 ost_geom_bias)。
节点值 values 第一轴最快(values[i + nx·j]),与 OpenMM Continuous2DFunction 相同。节点在 [lo, hi] 上等距、含两端;
周期轴要求首尾节点值相等(OpenMM 的要求)。

coefficients() 是 openmm-ES ost_spline_axis.h(OpenMM 8.5.2 SplineFitter 的 createNaturalSpline / createPeriodicSpline /
solveTridiagonalMatrix / evaluateSplineDerivative)与 create2DSpline 系数循环的 numpy 移植,运算次序照抄;与 OpenMM 的
一致性由测试用 OpenMM 原生 CustomCVForce + Continuous{1,2}DFunction 对拍(tests/md/test_torsion_table.py)。
evaluate() 给 oracle 用,能接受复数自变量(复数步长求导:取格子只看实部)。
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi
TORSION_LO, TORSION_HI = -np.pi, np.pi  # 二面角表的网格(周期,openmm-ES 的周期网格都是 [−π, π])


class _Axis:
    """一条轴的预分解(ost_spline_axis.h Axis1D)。"""

    def __init__(self, x, periodic):
        x = np.asarray(x, dtype=np.float64)
        n = len(x)
        self.n, self.periodic, self.x = n, periodic, x
        self.nodes = []
        for t in x:
            lower, upper = 0, n - 1
            while upper - lower > 1:
                middle = (upper + lower) // 2
                if x[middle] > t:
                    upper = middle
                else:
                    lower = middle
            dx = x[upper] - x[lower]
            aa = (x[upper] - t) / dx
            bb = 1.0 - aa
            self.nodes.append((lower, upper, dx, -1.0 / dx, 1.0 - 3.0 * aa * aa, 3.0 * bb * bb - 1.0))
        if not periodic:
            m = n
            a, b, c = np.zeros(m), np.zeros(m), np.zeros(m)
            b[0] = 1.0
            for i in range(1, n - 1):
                a[i] = x[i] - x[i - 1]
                b[i] = 2.0 * (x[i + 1] - x[i - 1])
                c[i] = x[i + 1] - x[i]
            b[n - 1] = 1.0
            self.m, self.a, self.b, self.c = m, a, b, c
            self._factor()
            return
        m = n - 1
        a, b, c = np.zeros(m), np.zeros(m), np.zeros(m)
        a[0] = x[n - 1] - x[n - 2]
        b[0] = 2.0 * (x[1] - x[0] + x[n - 1] - x[n - 2])
        c[0] = x[1] - x[0]
        for i in range(1, n - 1):
            a[i] = x[i] - x[i - 1]
            b[i] = 2.0 * (x[i + 1] - x[i - 1])
            c[i] = x[i + 1] - x[i]
        beta, alpha, gamma = a[0], c[m - 1], -b[0]
        b[0] -= gamma
        b[m - 1] -= alpha * beta / gamma
        self.m, self.a, self.b, self.c = m, a, b, c
        self.sm_beta, self.sm_gamma = beta, gamma
        self._factor()
        u = np.zeros(m)
        u[0], u[m - 1] = gamma, alpha
        self.z = self._solve(u)
        self.sm_den = 1.0 + self.z[0] + beta * self.z[m - 1] / gamma

    def _factor(self):
        m, a, b, c = self.m, self.a, self.b, self.c
        self.g, self.beta_i = np.zeros(m), np.zeros(m)
        self.beta_i[0] = beta = b[0]
        for i in range(1, m):
            self.g[i] = c[i - 1] / beta
            beta = b[i] - a[i] * self.g[i]
            self.beta_i[i] = beta

    def _solve(self, rhs):
        """rhs:(m,) 或 (m, L)(L 条线一起解,逐元素运算与单条线相同)。"""
        m = self.m
        sol = np.zeros_like(rhs, dtype=np.float64)
        sol[0] = rhs[0] / self.b[0]
        for i in range(1, m):
            sol[i] = (rhs[i] - self.a[i] * sol[i - 1]) / self.beta_i[i]
        for i in range(m - 2, -1, -1):
            sol[i] -= self.g[i + 1] * sol[i + 1]
        return sol

    def second_derivatives(self, y):
        """SplineFitter::createSpline 的 y'';y:(n,) 或 (n, L)(每列一条线)。"""
        x, n, m = self.x, self.n, self.m
        y = np.asarray(y, dtype=np.float64)
        w = np.zeros_like(y)
        for i in range(1, n - 1):
            w[i] = 6.0 * ((y[i + 1] - y[i]) / (x[i + 1] - x[i]) - (y[i] - y[i - 1]) / (x[i] - x[i - 1]))
        if not self.periodic:
            w[0] = w[n - 1] = 0.0
            return self._solve(w)
        if np.any(np.abs(y[0] - y[n - 1]) > 1e-15 + 1e-15 * np.abs(y[n - 1])):  # OpenMM 的 notEqual
            raise ValueError("periodic table: the first and last node values must be equal (OpenMM's requirement)")
        w[0] = 6.0 * ((y[1] - y[0]) / (x[1] - x[0]) - (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2]))
        d = self._solve(w[:m])
        scale = (d[0] + self.sm_beta * d[m - 1] / self.sm_gamma) / self.sm_den
        d = d - (np.multiply.outer(self.z, scale) if d.ndim == 2 else scale * self.z)
        return np.concatenate([d, d[:1]])

    def node_derivatives(self, y):
        """各节点的 dy/dx(OpenMM evaluateSplineDerivative 在节点处的值);y:(n,) 或 (n, L)。"""
        y = np.asarray(y, dtype=np.float64)
        d = self.second_derivatives(y)
        out = np.zeros_like(y)
        for j, (lo, up, dx, dadx, wl, wu) in enumerate(self.nodes):
            out[j] = dadx * y[lo] - dadx * y[up] + (wl * d[lo] + wu * d[up]) * dx / 6.0
        return out


# create2DSpline 的权重表(OpenMM SplineFitter.cpp,同 ost_spline_host.cpp)
_WT = np.array([
    1, 0, -3, 2, 0, 0, 0, 0, -3, 0, 9, -6, 2, 0, -6, 4,
    0, 0, 0, 0, 0, 0, 0, 0, 3, 0, -9, 6, -2, 0, 6, -4,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, -6, 0, 0, -6, 4,
    0, 0, 3, -2, 0, 0, 0, 0, 0, 0, -9, 6, 0, 0, 6, -4,
    0, 0, 0, 0, 1, 0, -3, 2, -2, 0, 6, -4, 1, 0, -3, 2,
    0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 3, -2, 1, 0, -3, 2,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -3, 2, 0, 0, 3, -2,
    0, 0, 0, 0, 0, 0, 3, -2, 0, 0, -6, 4, 0, 0, 3, -2,
    0, 1, -2, 1, 0, 0, 0, 0, 0, -3, 6, -3, 0, 2, -4, 2,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 3, -6, 3, 0, -2, 4, -2,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -3, 3, 0, 0, 2, -2,
    0, 0, -1, 1, 0, 0, 0, 0, 0, 0, 3, -3, 0, 0, -2, 2,
    0, 0, 0, 0, 0, 1, -2, 1, 0, -2, 4, -2, 0, 1, -2, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 2, -1, 0, 1, -2, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, -1, 0, 0, -1, 1,
    0, 0, 0, 0, 0, 0, -1, 1, 0, 0, 2, -2, 0, 0, -1, 1], dtype=np.float64).reshape(16, 16)  # [m][k]


# create3DSpline 的稀疏 64×64 权重(OpenMM 8.5.0 openmmapi/src/SplineFitter.cpp 的 packed wt[],逐字抄来;
# 每行:元素个数,再接 (rhs 下标, 权重) 对)。2026-12-15 从 GitHub openmm/openmm tag 8.5.0 取的源码,
# 副本在 experiments/2026-12-15_kc_table_bias/upstream_openmm/。
_WT3_PACKED = (
    1, 0, 1, 1, 8, 1, 4, 0, -3, 1, 3, 8, -2, 9, -1, 4, 0, 2, 1, -2, 8, 1, 9, 1, 1, 16, 1, 1, 32, 1, 4, 16, -3, 17,
    3, 32, -2, 33, -1, 4, 16, 2, 17, -2, 32, 1, 33, 1, 4, 0, -3, 2, 3, 16, -2, 18, -1, 4, 8, -3, 10, 3, 32, -2,
    34, -1, 16, 0, 9, 1, -9, 2, -9, 3, 9, 8, 6, 9, 3, 10, -6, 11, -3, 16, 6, 17, -6, 18, 3, 19, -3, 32, 4, 33, 2,
    34, 2, 35, 1, 16, 0, -6, 1, 6, 2, 6, 3, -6, 8, -3, 9, -3, 10, 3, 11, 3, 16, -4, 17, 4, 18, -2, 19, 2, 32, -2,
    33, -2, 34, -1, 35, -1, 4, 0, 2, 2, -2, 16, 1, 18, 1, 4, 8, 2, 10, -2, 32, 1, 34, 1, 16, 0, -6, 1, 6, 2, 6, 3,
    -6, 8, -4, 9, -2, 10, 4, 11, 2, 16, -3, 17, 3, 18, -3, 19, 3, 32, -2, 33, -1, 34, -2, 35, -1, 16, 0, 4, 1, -4,
    2, -4, 3, 4, 8, 2, 9, 2, 10, -2, 11, -2, 16, 2, 17, -2, 18, 2, 19, -2, 32, 1, 33, 1, 34, 1, 35, 1, 1, 24, 1,
    1, 40, 1, 4, 24, -3, 25, 3, 40, -2, 41, -1, 4, 24, 2, 25, -2, 40, 1, 41, 1, 1, 48, 1, 1, 56, 1, 4, 48, -3, 49,
    3, 56, -2, 57, -1, 4, 48, 2, 49, -2, 56, 1, 57, 1, 4, 24, -3, 26, 3, 48, -2, 50, -1, 4, 40, -3, 42, 3, 56, -2,
    58, -1, 16, 24, 9, 25, -9, 26, -9, 27, 9, 40, 6, 41, 3, 42, -6, 43, -3, 48, 6, 49, -6, 50, 3, 51, -3, 56, 4,
    57, 2, 58, 2, 59, 1, 16, 24, -6, 25, 6, 26, 6, 27, -6, 40, -3, 41, -3, 42, 3, 43, 3, 48, -4, 49, 4, 50, -2,
    51, 2, 56, -2, 57, -2, 58, -1, 59, -1, 4, 24, 2, 26, -2, 48, 1, 50, 1, 4, 40, 2, 42, -2, 56, 1, 58, 1, 16, 24,
    -6, 25, 6, 26, 6, 27, -6, 40, -4, 41, -2, 42, 4, 43, 2, 48, -3, 49, 3, 50, -3, 51, 3, 56, -2, 57, -1, 58, -2,
    59, -1, 16, 24, 4, 25, -4, 26, -4, 27, 4, 40, 2, 41, 2, 42, -2, 43, -2, 48, 2, 49, -2, 50, 2, 51, -2, 56, 1,
    57, 1, 58, 1, 59, 1, 4, 0, -3, 4, 3, 24, -2, 28, -1, 4, 8, -3, 12, 3, 40, -2, 44, -1, 16, 0, 9, 1, -9, 4, -9,
    5, 9, 8, 6, 9, 3, 12, -6, 13, -3, 24, 6, 25, -6, 28, 3, 29, -3, 40, 4, 41, 2, 44, 2, 45, 1, 16, 0, -6, 1, 6,
    4, 6, 5, -6, 8, -3, 9, -3, 12, 3, 13, 3, 24, -4, 25, 4, 28, -2, 29, 2, 40, -2, 41, -2, 44, -1, 45, -1, 4, 16,
    -3, 20, 3, 48, -2, 52, -1, 4, 32, -3, 36, 3, 56, -2, 60, -1, 16, 16, 9, 17, -9, 20, -9, 21, 9, 32, 6, 33, 3,
    36, -6, 37, -3, 48, 6, 49, -6, 52, 3, 53, -3, 56, 4, 57, 2, 60, 2, 61, 1, 16, 16, -6, 17, 6, 20, 6, 21, -6,
    32, -3, 33, -3, 36, 3, 37, 3, 48, -4, 49, 4, 52, -2, 53, 2, 56, -2, 57, -2, 60, -1, 61, -1, 16, 0, 9, 2, -9,
    4, -9, 6, 9, 16, 6, 18, 3, 20, -6, 22, -3, 24, 6, 26, -6, 28, 3, 30, -3, 48, 4, 50, 2, 52, 2, 54, 1, 16, 8, 9,
    10, -9, 12, -9, 14, 9, 32, 6, 34, 3, 36, -6, 38, -3, 40, 6, 42, -6, 44, 3, 46, -3, 56, 4, 58, 2, 60, 2, 62, 1,
    64, 0, -27, 1, 27, 2, 27, 3, -27, 4, 27, 5, -27, 6, -27, 7, 27, 8, -18, 9, -9, 10, 18, 11, 9, 12, 18, 13, 9,
    14, -18, 15, -9, 16, -18, 17, 18, 18, -9, 19, 9, 20, 18, 21, -18, 22, 9, 23, -9, 24, -18, 25, 18, 26, 18, 27,
    -18, 28, -9, 29, 9, 30, 9, 31, -9, 32, -12, 33, -6, 34, -6, 35, -3, 36, 12, 37, 6, 38, 6, 39, 3, 40, -12, 41,
    -6, 42, 12, 43, 6, 44, -6, 45, -3, 46, 6, 47, 3, 48, -12, 49, 12, 50, -6, 51, 6, 52, -6, 53, 6, 54, -3, 55, 3,
    56, -8, 57, -4, 58, -4, 59, -2, 60, -4, 61, -2, 62, -2, 63, -1, 64, 0, 18, 1, -18, 2, -18, 3, 18, 4, -18, 5,
    18, 6, 18, 7, -18, 8, 9, 9, 9, 10, -9, 11, -9, 12, -9, 13, -9, 14, 9, 15, 9, 16, 12, 17, -12, 18, 6, 19, -6,
    20, -12, 21, 12, 22, -6, 23, 6, 24, 12, 25, -12, 26, -12, 27, 12, 28, 6, 29, -6, 30, -6, 31, 6, 32, 6, 33, 6,
    34, 3, 35, 3, 36, -6, 37, -6, 38, -3, 39, -3, 40, 6, 41, 6, 42, -6, 43, -6, 44, 3, 45, 3, 46, -3, 47, -3, 48,
    8, 49, -8, 50, 4, 51, -4, 52, 4, 53, -4, 54, 2, 55, -2, 56, 4, 57, 4, 58, 2, 59, 2, 60, 2, 61, 2, 62, 1, 63,
    1, 16, 0, -6, 2, 6, 4, 6, 6, -6, 16, -3, 18, -3, 20, 3, 22, 3, 24, -4, 26, 4, 28, -2, 30, 2, 48, -2, 50, -2,
    52, -1, 54, -1, 16, 8, -6, 10, 6, 12, 6, 14, -6, 32, -3, 34, -3, 36, 3, 38, 3, 40, -4, 42, 4, 44, -2, 46, 2,
    56, -2, 58, -2, 60, -1, 62, -1, 64, 0, 18, 1, -18, 2, -18, 3, 18, 4, -18, 5, 18, 6, 18, 7, -18, 8, 12, 9, 6,
    10, -12, 11, -6, 12, -12, 13, -6, 14, 12, 15, 6, 16, 9, 17, -9, 18, 9, 19, -9, 20, -9, 21, 9, 22, -9, 23, 9,
    24, 12, 25, -12, 26, -12, 27, 12, 28, 6, 29, -6, 30, -6, 31, 6, 32, 6, 33, 3, 34, 6, 35, 3, 36, -6, 37, -3,
    38, -6, 39, -3, 40, 8, 41, 4, 42, -8, 43, -4, 44, 4, 45, 2, 46, -4, 47, -2, 48, 6, 49, -6, 50, 6, 51, -6, 52,
    3, 53, -3, 54, 3, 55, -3, 56, 4, 57, 2, 58, 4, 59, 2, 60, 2, 61, 1, 62, 2, 63, 1, 64, 0, -12, 1, 12, 2, 12, 3,
    -12, 4, 12, 5, -12, 6, -12, 7, 12, 8, -6, 9, -6, 10, 6, 11, 6, 12, 6, 13, 6, 14, -6, 15, -6, 16, -6, 17, 6,
    18, -6, 19, 6, 20, 6, 21, -6, 22, 6, 23, -6, 24, -8, 25, 8, 26, 8, 27, -8, 28, -4, 29, 4, 30, 4, 31, -4, 32,
    -3, 33, -3, 34, -3, 35, -3, 36, 3, 37, 3, 38, 3, 39, 3, 40, -4, 41, -4, 42, 4, 43, 4, 44, -2, 45, -2, 46, 2,
    47, 2, 48, -4, 49, 4, 50, -4, 51, 4, 52, -2, 53, 2, 54, -2, 55, 2, 56, -2, 57, -2, 58, -2, 59, -2, 60, -1, 61,
    -1, 62, -1, 63, -1, 4, 0, 2, 4, -2, 24, 1, 28, 1, 4, 8, 2, 12, -2, 40, 1, 44, 1, 16, 0, -6, 1, 6, 4, 6, 5, -6,
    8, -4, 9, -2, 12, 4, 13, 2, 24, -3, 25, 3, 28, -3, 29, 3, 40, -2, 41, -1, 44, -2, 45, -1, 16, 0, 4, 1, -4, 4,
    -4, 5, 4, 8, 2, 9, 2, 12, -2, 13, -2, 24, 2, 25, -2, 28, 2, 29, -2, 40, 1, 41, 1, 44, 1, 45, 1, 4, 16, 2, 20,
    -2, 48, 1, 52, 1, 4, 32, 2, 36, -2, 56, 1, 60, 1, 16, 16, -6, 17, 6, 20, 6, 21, -6, 32, -4, 33, -2, 36, 4, 37,
    2, 48, -3, 49, 3, 52, -3, 53, 3, 56, -2, 57, -1, 60, -2, 61, -1, 16, 16, 4, 17, -4, 20, -4, 21, 4, 32, 2, 33,
    2, 36, -2, 37, -2, 48, 2, 49, -2, 52, 2, 53, -2, 56, 1, 57, 1, 60, 1, 61, 1, 16, 0, -6, 2, 6, 4, 6, 6, -6, 16,
    -4, 18, -2, 20, 4, 22, 2, 24, -3, 26, 3, 28, -3, 30, 3, 48, -2, 50, -1, 52, -2, 54, -1, 16, 8, -6, 10, 6, 12,
    6, 14, -6, 32, -4, 34, -2, 36, 4, 38, 2, 40, -3, 42, 3, 44, -3, 46, 3, 56, -2, 58, -1, 60, -2, 62, -1, 64, 0,
    18, 1, -18, 2, -18, 3, 18, 4, -18, 5, 18, 6, 18, 7, -18, 8, 12, 9, 6, 10, -12, 11, -6, 12, -12, 13, -6, 14,
    12, 15, 6, 16, 12, 17, -12, 18, 6, 19, -6, 20, -12, 21, 12, 22, -6, 23, 6, 24, 9, 25, -9, 26, -9, 27, 9, 28,
    9, 29, -9, 30, -9, 31, 9, 32, 8, 33, 4, 34, 4, 35, 2, 36, -8, 37, -4, 38, -4, 39, -2, 40, 6, 41, 3, 42, -6,
    43, -3, 44, 6, 45, 3, 46, -6, 47, -3, 48, 6, 49, -6, 50, 3, 51, -3, 52, 6, 53, -6, 54, 3, 55, -3, 56, 4, 57,
    2, 58, 2, 59, 1, 60, 4, 61, 2, 62, 2, 63, 1, 64, 0, -12, 1, 12, 2, 12, 3, -12, 4, 12, 5, -12, 6, -12, 7, 12,
    8, -6, 9, -6, 10, 6, 11, 6, 12, 6, 13, 6, 14, -6, 15, -6, 16, -8, 17, 8, 18, -4, 19, 4, 20, 8, 21, -8, 22, 4,
    23, -4, 24, -6, 25, 6, 26, 6, 27, -6, 28, -6, 29, 6, 30, 6, 31, -6, 32, -4, 33, -4, 34, -2, 35, -2, 36, 4, 37,
    4, 38, 2, 39, 2, 40, -3, 41, -3, 42, 3, 43, 3, 44, -3, 45, -3, 46, 3, 47, 3, 48, -4, 49, 4, 50, -2, 51, 2, 52,
    -4, 53, 4, 54, -2, 55, 2, 56, -2, 57, -2, 58, -1, 59, -1, 60, -2, 61, -2, 62, -1, 63, -1, 16, 0, 4, 2, -4, 4,
    -4, 6, 4, 16, 2, 18, 2, 20, -2, 22, -2, 24, 2, 26, -2, 28, 2, 30, -2, 48, 1, 50, 1, 52, 1, 54, 1, 16, 8, 4,
    10, -4, 12, -4, 14, 4, 32, 2, 34, 2, 36, -2, 38, -2, 40, 2, 42, -2, 44, 2, 46, -2, 56, 1, 58, 1, 60, 1, 62, 1,
    64, 0, -12, 1, 12, 2, 12, 3, -12, 4, 12, 5, -12, 6, -12, 7, 12, 8, -8, 9, -4, 10, 8, 11, 4, 12, 8, 13, 4, 14,
    -8, 15, -4, 16, -6, 17, 6, 18, -6, 19, 6, 20, 6, 21, -6, 22, 6, 23, -6, 24, -6, 25, 6, 26, 6, 27, -6, 28, -6,
    29, 6, 30, 6, 31, -6, 32, -4, 33, -2, 34, -4, 35, -2, 36, 4, 37, 2, 38, 4, 39, 2, 40, -4, 41, -2, 42, 4, 43,
    2, 44, -4, 45, -2, 46, 4, 47, 2, 48, -3, 49, 3, 50, -3, 51, 3, 52, -3, 53, 3, 54, -3, 55, 3, 56, -2, 57, -1,
    58, -2, 59, -1, 60, -2, 61, -1, 62, -2, 63, -1, 64, 0, 8, 1, -8, 2, -8, 3, 8, 4, -8, 5, 8, 6, 8, 7, -8, 8, 4,
    9, 4, 10, -4, 11, -4, 12, -4, 13, -4, 14, 4, 15, 4, 16, 4, 17, -4, 18, 4, 19, -4, 20, -4, 21, 4, 22, -4, 23,
    4, 24, 4, 25, -4, 26, -4, 27, 4, 28, 4, 29, -4, 30, -4, 31, 4, 32, 2, 33, 2, 34, 2, 35, 2, 36, -2, 37, -2, 38,
    -2, 39, -2, 40, 2, 41, 2, 42, -2, 43, -2, 44, 2, 45, 2, 46, -2, 47, -2, 48, 2, 49, -2, 50, 2, 51, -2, 52, 2,
    53, -2, 54, 2, 55, -2, 56, 1, 57, 1, 58, 1, 59, 1, 60, 1, 61, 1, 62, 1, 63, 1)


def _wt3_rows():
    rows, i = [], 0
    for _ in range(64):
        ne = _WT3_PACKED[i]
        i += 1
        rows.append([(_WT3_PACKED[i + 2 * q], _WT3_PACKED[i + 2 * q + 1]) for q in range(ne)])
        i += 2 * ne
    return rows


_WT3 = _wt3_rows()


def n_coefficients(shape):
    """系数表长度:1D 2n,2D 16(nx−1)(ny−1),3D 64(nx−1)(ny−1)(nz−1)。"""
    if len(shape) == 1:
        return 2 * int(shape[0])
    if len(shape) == 2:
        return 16 * (int(shape[0]) - 1) * (int(shape[1]) - 1)
    if len(shape) == 3:
        return 64 * (int(shape[0]) - 1) * (int(shape[1]) - 1) * (int(shape[2]) - 1)
    raise ValueError(f"table shape {shape}: only 1D, 2D and 3D tables")


def coefficients(values, shape, limits=None, periodic=True):
    """节点值 → 系数表(布局见模块头)。limits = [lo0, hi0(, lo1, hi1)],缺省为二面角网格 [−π, π]。"""
    shape = [int(s) for s in shape]
    if limits is None:
        limits = [TORSION_LO, TORSION_HI] * len(shape)
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size != int(np.prod(shape)):
        raise ValueError(f"table has {v.size} node values, shape {shape} needs {int(np.prod(shape))}")
    if any(s < (3 if periodic else 2) for s in shape):
        raise ValueError(f"table shape {shape}: at least {3 if periodic else 2} nodes per axis")
    axes = [np.linspace(limits[2 * a], limits[2 * a + 1], n) for a, n in enumerate(shape)]
    if len(shape) == 1:
        return np.concatenate([v, _Axis(axes[0], periodic).second_derivatives(v)])
    if len(shape) == 3:
        return _coefficients3(v, shape, axes, periodic)
    if len(shape) != 2:
        raise ValueError(f"table shape {shape}: only 1D, 2D and 3D tables")
    nx, ny = shape
    ax, ay = _Axis(axes[0], periodic), _Axis(axes[1], periodic)
    V = v.reshape(ny, nx)                      # V[j, i] = values[i + nx j]
    d1 = ax.node_derivatives(V.T).T            # d/dx(沿每一行),[j, i]
    d2 = ay.node_derivatives(V)                # d/dy(沿每一列),[j, i]
    d12 = ax.node_derivatives(d2.T).T          # d²/dxdy
    X, Y = axes
    dx = (X[1:] - X[:-1])[None, :]             # [1, nx-1]
    dy = (Y[1:] - Y[:-1])[:, None]             # [ny-1, 1]
    rhs = []
    for arr, scales in ((V, ()), (d1, (dx,)), (d2, (dy,)), (d12, (dx, dy))):
        for (oj, oi) in ((0, 0), (0, 1), (1, 1), (1, 0)):   # 四个角:(i,j)、(i+1,j)、(i+1,j+1)、(i,j+1)
            r = arr[oj:oj + ny - 1, oi:oi + nx - 1]
            for sc in scales:                                # OpenMM 的结合次序:(e12·Δx)·Δy
                r = r * sc
            rhs.append(r)
    out = np.zeros((ny - 1, nx - 1, 16))
    for k in range(16):  # OpenMM 的求和次序(m = 0..15),逐格逐元素
        acc = np.zeros((ny - 1, nx - 1))
        for m in range(16):
            acc = acc + _WT[m, k] * rhs[m]
        out[:, :, k] = acc
    return out.ravel()                         # 格子 (i, j) 在 i + (nx−1) j


def _coefficients3(v, shape, axes, periodic):
    """SplineFitter::create3DSpline 的移植(运算与次序照抄;OpenMM 的线程只分配互不相关的线 / 格子,不影响结果)。"""
    nx, ny, nz = shape
    V = v.reshape(nz, ny, nx)                  # V[k, j, i] = values[i + nx j + nx ny k]
    A = [_Axis(axes[0], periodic), _Axis(axes[1], periodic), _Axis(axes[2], periodic)]
    # 沿某一轴求节点导数:把该轴挪到最前面,其余轴压成列,一起解
    perm = {0: (2, 1, 0), 1: (1, 2, 0), 2: (0, 1, 2)}  # 数组轴序 (k, j, i) 中 x 轴是 2、y 是 1、z 是 0

    def d(arr, axis):
        t = np.transpose(arr, perm[axis])
        out = A[axis].node_derivatives(t.reshape(t.shape[0], -1)).reshape(t.shape)
        return np.transpose(out, np.argsort(perm[axis]))

    d1, d2, d3 = d(V, 0), d(V, 1), d(V, 2)
    d12, d23, d13 = d(d2, 0), d(d3, 1), d(d1, 2)
    d123 = d(d23, 0)
    X, Y, Z = axes
    dx = (X[1:] - X[:-1])[None, None, :]
    dy = (Y[1:] - Y[:-1])[None, :, None]
    dz = (Z[1:] - Z[:-1])[:, None, None]
    corners = ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1))  # (dk, dj, di)
    rhs = []
    for arr, scales in ((V, ()), (d1, (dx,)), (d2, (dy,)), (d3, (dz,)), (d12, (dx, dy)), (d13, (dx, dz)),
                        (d23, (dy, dz)), (d123, (dx, dy, dz))):
        for (ok, oj, oi) in corners:
            r = arr[ok:ok + nz - 1, oj:oj + ny - 1, oi:oi + nx - 1]
            for sc in scales:                  # OpenMM 的结合次序:((e·Δx)·Δy)·Δz
                r = r * sc
            rhs.append(r)
    out = np.zeros((nz - 1, ny - 1, nx - 1, 64))
    for m in range(64):                        # coeff[m] = Σ weight·rhs[idx],按 OpenMM 的对序累加
        acc = np.zeros((nz - 1, ny - 1, nx - 1))
        for idx, w in _WT3[m]:
            acc = acc + w * rhs[idx]
        out[..., m] = acc
    return out.ravel()                         # 格子 (i, j, k) 在 i + (nx−1)(j + (ny−1) k)


def _locate(s, lo, hi, n, periodic):
    """自变量 → (格子号, 格内坐标, h);周期轴先折回到 [lo, hi)。只看实部选格子(复数步长)。"""
    P = hi - lo
    t = lo + ((s - lo) - np.floor((np.real(s) - lo) / P) * P) if periodic else s
    h = P / (n - 1)
    i = int(np.floor((np.real(t) - lo) / h))
    i = min(max(i, 0), n - 2)
    return i, (t - (lo + i * h)) / h, h


def evaluate(coeffs, shape, s, limits=None, periodic=True):
    """表在 s(长度 1 或 2)处的值;s 可为复数。"""
    shape = [int(n) for n in shape]
    if limits is None:
        limits = [TORSION_LO, TORSION_HI] * len(shape)
    if len(shape) == 1:
        n = shape[0]
        i, b, h = _locate(s[0], limits[0], limits[1], n, periodic)
        a = 1.0 - b
        y, y2 = coeffs[:n], coeffs[n:]
        return a * y[i] + b * y[i + 1] + ((a ** 3 - a) * y2[i] + (b ** 3 - b) * y2[i + 1]) * h * h / 6.0
    if len(shape) == 3:
        nx, ny, nz = shape
        i, t, _ = _locate(s[0], limits[0], limits[1], nx, periodic)
        j, u, _ = _locate(s[1], limits[2], limits[3], ny, periodic)
        k, w, _ = _locate(s[2], limits[4], limits[5], nz, periodic)
        base = 64 * (i + (nx - 1) * (j + (ny - 1) * k))
        c = coeffs[base:base + 64]
        f = 0.0
        for a in range(4):
            for b in range(4):
                for q in range(4):
                    f = f + c[a + 4 * b + 16 * q] * t ** a * u ** b * w ** q
        return f
    nx, ny = shape
    i, t, _ = _locate(s[0], limits[0], limits[1], nx, periodic)
    j, u, _ = _locate(s[1], limits[2], limits[3], ny, periodic)
    c = coeffs[16 * (i + (nx - 1) * j):16 * (i + (nx - 1) * j) + 16]
    f = 0.0
    for a in range(4):
        for b in range(4):
            f = f + c[4 * a + b] * t ** a * u ** b
    return f
