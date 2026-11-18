"""几何工具:位移与距离(05 §3:PBC 时取正交盒最小镜像)。

complex 安全:能量函数要能接受 complex 坐标(测试用 complex-step 求导验证
F = -∇U)。最小镜像的整数平移只按实部计算——它在局部是常数,对导数无贡献。
"""
from __future__ import annotations

import numpy as np


def displacement(xi, xj, box=None):
    """x_i − x_j;box 非 None 时按正交盒最小镜像。"""
    d = xi - xj
    if box is not None:
        L = np.asarray(box, dtype=np.float64)
        d = d - L * np.round(np.real(d) / L)
    return d


def norm(d):
    """沿最后一维的欧氏长度;不用 abs/linalg.norm,保持 complex 解析性。"""
    return np.sqrt(np.sum(d * d, axis=-1))
