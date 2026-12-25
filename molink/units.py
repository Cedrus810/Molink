"""长度换成 nm 的 numpy 数组(2026-12-23)。np.asarray 会静默丢掉 OpenMM Quantity 的单位(10 Å 变成 10),收坐标、盒子的入口都先过这里。"""
from __future__ import annotations


def _has_units(x) -> bool:
    return hasattr(x, "value_in_unit") or isinstance(x, (list, tuple)) and any(_has_units(v) for v in x)


def nm(x):
    """数(当作 nm)、Quantity、它们的列表(含 Vec3、每帧一个 Quantity)→ float64 数组;不是长度单位时抛 TypeError;None → None。"""
    import numpy as np
    if x is None:
        return None
    if hasattr(x, "value_in_unit"):
        import openmm.unit as u
        return np.asarray(x.value_in_unit(u.nanometer), dtype=float)
    if _has_units(x):
        return np.array([nm(v) for v in x])
    return np.asarray(x, dtype=float)
