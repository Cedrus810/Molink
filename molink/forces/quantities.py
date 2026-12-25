"""模块另写的物理量(2026-12-22,ABI v1):读 System 里开了 setReportVirial / setReportAtomEnergies 的 MOLINKForce,各模块按权重求和(只观测的模块不算)。"""
from __future__ import annotations


def _forces(system):
    try:
        import molinkforce
    except ImportError:
        return []
    M = molinkforce.MOLINKForce
    return [M.cast(f) for f in system.getForces() if M.isinstance(f)]


def weights(force, context) -> list:
    """每个模块当前的有效权重;不给力的模块与只观测的模块为 0(docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md)。"""
    out = []
    for m in range(force.getNumModules()):
        if not force.getModuleProducesForces(m):
            out.append(0.0)
        elif not hasattr(force, "setModuleWeight"):  # 之前的构建
            out.append(1.0)
        elif force.getModuleObserveOnly(m):
            out.append(0.0)
        else:
            p = force.getModuleWeightParameter(m)
            out.append(force.getModuleWeight(m) * (context.getParameter(p) if p else 1.0))
    return out


def _sum(context, asks, getter):
    import numpy as np
    parts = [w * np.asarray(getattr(f, getter)(context, m), dtype=float) for f in _forces(context.getSystem())
             if getattr(f, asks, bool)() for m, w in enumerate(weights(f, context)) if w != 0]
    return sum(parts) if parts else None


def virial(context):
    """最近一次力评估的 dE/dh(3×3,行是盒矢量 a、b、c,分数坐标固定,kJ/mol/nm),只含要求了维里的 MOLINKForce;没有时 None。
    它们对压强的贡献(kJ/mol/nm³)= −tr(hᵀ·dE/dh) / (3V),不含动能项。"""
    w = _sum(context, "getReportVirial", "getModuleVirial")
    return None if w is None else w.reshape(3, 3)


def atom_energies(context):
    """最近一次力评估的每原子能量(N,kJ/mol),只含要求了每原子能量的 MOLINKForce;没有时 None。"""
    return _sum(context, "getReportAtomEnergies", "getModuleAtomEnergies")
