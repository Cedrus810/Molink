"""几何工具:位移与距离(05 §3:PBC 时取最小镜像;2026-12-09 起支持 OpenMM 约化三斜盒)。

complex 安全:能量函数要能接受 complex 坐标(测试用 complex-step 求导验证
F = -∇U)。最小镜像的整数平移只按实部计算——它在局部是常数,对导数无贡献。
"""
from __future__ import annotations

import numpy as np


def displacement(xi, xj, box=None):
    """x_i − x_j;box 非 None 时取最小镜像。

    box 为 3 个边长时按正交盒(与 2026-12-09 以前相同);为 3×3 约化盒向量或 6 个数 {ax,by,cz,bx,cx,cy} 时
    按 OpenMM 约化三斜盒,先减 c、再减 b、最后减 a(与 CUDA kc_min_image 同序)。"""
    d = xi - xj
    if box is not None:
        L = np.asarray(box, dtype=np.float64)
        if L.shape == (3,):
            return d - L * np.round(np.real(d) / L)
        from ...backends.cuda.binding_table import pack_box
        ax, by, cz, bx, cx, cy = pack_box(L)
        d = np.array(d, copy=True)
        sz = np.round(np.real(d[..., 2]) / cz)
        d[..., 0] = d[..., 0] - sz * cx
        d[..., 1] = d[..., 1] - sz * cy
        d[..., 2] = d[..., 2] - cz * sz
        sy = np.round(np.real(d[..., 1]) / by)
        d[..., 0] = d[..., 0] - sy * bx
        d[..., 1] = d[..., 1] - by * sy
        d[..., 0] = d[..., 0] - ax * np.round(np.real(d[..., 0]) / ax)
    return d


def norm(d):
    """沿最后一维的欧氏长度;不用 abs/linalg.norm,保持 complex 解析性。"""
    return np.sqrt(np.sum(d * d, axis=-1))
