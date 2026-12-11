"""轨道 B:OpenMM 8.6.1 对齐子集(04 §2.2;D-2 钉版本,用 openmm_8.6_dev)。

只在严格可对齐的子集上比,逐算子分 force group 取能量/力:
- harmonic_bond   → HarmonicBondForce(E = ½k(r − r0)²,PBC 时最小镜像)
- lj_cutoff       → NonbondedForce:电荷 0;CutoffPeriodic / CutoffNonPeriodic;
                    关闭 dispersion correction 与 switching(= plain truncation,SS-6);
                    1-2 排除用 addException(i, j, 0, σ, 0)
- cv_distance_bias→ CustomBondForce("0.5*k*(r-d0)^2")
对不齐的项不硬比(RFC §16.1):cv_contact_bias(组重叠计数约定、PBC 下需
cutoff ≤ 半盒)、rmsd_observer(OpenMM RMSDForce 是力项而非观测)——
evaluate() 对它们抛 NotAligned,由报告分栏列出。
平台:Reference 与 CUDA(Precision=double)双跑(04 §2.2)。
"""
from __future__ import annotations

import numpy as np

ALIGNED = ("harmonic_bond", "lj_cutoff", "cv_distance_bias")


class NotAligned(Exception):
    pass


def openmm_version():
    import openmm
    return openmm.__version__, openmm.version.git_revision


def _system(op_type, params, n, box, bonds):
    import openmm as mm
    sys_ = mm.System()
    for _ in range(n):
        sys_.addParticle(1.0)
    if box is not None:  # 3 个边长或约化三斜盒(3×3 / 6 个数,2026-12-09)
        from ..backends.cuda.binding_table import pack_box
        ax, by, cz, bx, cx, cy = pack_box(box)
        sys_.setDefaultPeriodicBoxVectors(mm.Vec3(ax, 0, 0), mm.Vec3(bx, by, 0), mm.Vec3(cx, cy, cz))
    b = np.asarray(bonds, dtype=np.int64).reshape(-1, 2)
    if op_type == "harmonic_bond":
        f = mm.HarmonicBondForce()
        for i, j in b:
            f.addBond(int(i), int(j), params["r0"], params["k"])
        f.setUsesPeriodicBoundaryConditions(box is not None)
    elif op_type == "lj_cutoff":
        f = mm.NonbondedForce()
        for _ in range(n):
            f.addParticle(0.0, params["sigma"], params["epsilon"])
        f.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic if box is not None
                             else mm.NonbondedForce.CutoffNonPeriodic)
        f.setCutoffDistance(params["cutoff"])
        f.setUseDispersionCorrection(False)
        f.setUseSwitchingFunction(False)
        for i, j in b:
            f.addException(int(i), int(j), 0.0, params["sigma"], 0.0)
    elif op_type == "cv_distance_bias":
        f = mm.CustomBondForce("0.5*k*(r-d0)^2")
        f.addPerBondParameter("k")
        f.addPerBondParameter("d0")
        f.addBond(int(params["i"]), int(params["j"]), [params["k"], params["d0"]])
        f.setUsesPeriodicBoundaryConditions(box is not None)
    else:
        raise NotAligned(op_type)
    sys_.addForce(f)
    return sys_


def evaluate(op_type, params, positions, box=None, bonds=(), platform="Reference"):
    """与 oracle.evaluate 同返回结构(无 records:OpenMM 轨道只比能量/力)。"""
    import openmm as mm
    x = np.asarray(positions, dtype=np.float64)
    sys_ = _system(op_type, params, len(x), box, bonds)
    props = {"Precision": "double"} if platform == "CUDA" else {}
    ctx = mm.Context(sys_, mm.VerletIntegrator(0.001),
                     mm.Platform.getPlatformByName(platform), props)
    ctx.setPositions(x)
    st = ctx.getState(getEnergy=True, getForces=True)
    e = st.getPotentialEnergy().value_in_unit(mm.unit.kilojoule_per_mole)
    f = np.asarray(st.getForces(asNumpy=True).value_in_unit(
        mm.unit.kilojoule_per_mole / mm.unit.nanometer), dtype=np.float64)
    del ctx
    return {"energy": float(e), "forces": f, "records": {}}
