"""rmsd_observer 的 CPU float64 参考实现(05 §3:Kabsch)。

去质心 → 协方差 H = XᵀY → SVD H = U·S·Vᵀ → 最优旋转 R = V·diag(1,1,s)·Uᵀ
(s = sign det(V·Uᵀ),只取真转动、排除镜像)→ RMSD = sqrt(mean_i |R·x_i − y_i|²)。
仅输出残差,不产力(R-09:observer 无写)。

"去质心"按不加权几何中心实现、组坐标不做 PBC 展开——05 未规定,见
operators/oracle/__init__.py 的"未确认"注记。
"""
from __future__ import annotations

import numpy as np


def kabsch_rotation(x_centered, y_centered):
    """使 Σ|R·x_i − y_i|² 最小的真转动 R(det R = +1)。"""
    h = x_centered.T @ y_centered
    u, _s, vt = np.linalg.svd(h)
    sign = 1.0 if np.linalg.det(vt.T @ u.T) >= 0.0 else -1.0
    return vt.T @ np.diag([1.0, 1.0, sign]) @ u.T


def kabsch_rmsd(x_group, ref):
    """x_group, ref: [M,3];返回 RMSD(nm)。"""
    x = np.asarray(x_group, dtype=np.float64)
    y = np.asarray(ref, dtype=np.float64)
    xc = x - x.mean(axis=0)
    yc = y - y.mean(axis=0)
    rot = kabsch_rotation(xc, yc)
    res = xc @ rot.T - yc
    return float(np.sqrt(np.mean(np.sum(res * res, axis=1))))
