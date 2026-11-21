"""B 里 OpenMM 实际持有的坐标是否被改动（diag.py 的后续；用户 2026-11-19："可以先查清楚"）。
1. Context B（DeepmdForce + NonbondedForce CutoffPeriodic 0.6，mixed）setPositions(md) -> 求一次力 -> getPositions 读回 pB；
2. 量 pB 与输入在最小镜像下的原子对间距之差（O–H 等全部 r<0.6 nm 的对）；
3. Context A（只有 DeepmdForce）分别在输入坐标和 pB 上求力，与 B 比。
"""
import os
import numpy as np
import openmm as mm
import openmm.unit as u
import openmm_nativeml as nml

PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
PT2 = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-20_dpa4_triton_levels/frozen_dpa4_mini_graph_t2.pt2"
KJNM = u.kilojoule_per_mole / u.nanometer
c = np.load(f"{PHASEA}/cfg.npz"); o = np.load(f"{PHASEA}/omm.npz")
sym = [str(s) for s in c["cubic/sym"]]; box = c["cubic/box"]; pos = o["md/pos"]
cuda = mm.Platform.getPlatformByName("CUDA")


def ctx_for(with_nb, prec="mixed"):
    s = mm.System()
    for x in sym:
        s.addParticle({"H": 1.008, "O": 15.999}.get(x, 12.0))
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
    if with_nb:
        nb = mm.NonbondedForce(); nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic); nb.setCutoffDistance(0.6)
        for _ in sym:
            nb.addParticle(0.0, 0.1, 0.0)
        s.addForce(nb)
    d = nml.DeepmdForce(PT2, sym, charge=0, multiplicity=1, periodic=True); d.setForceGroup(2); s.addForce(d)
    ctx = mm.Context(s, mm.VerletIntegrator(0.0005), cuda, {"Precision": prec})
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
    return ctx


def forces(ctx, p):
    ctx.setPositions([mm.Vec3(*x) for x in p])
    st = ctx.getState(getForces=True, getPositions=True, groups={2})
    return np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM)), np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer))


def pair_dist(p):
    d = p[None, :, :] - p[:, None, :]
    f = d @ np.linalg.inv(box); d = (f - np.round(f)) @ box
    return np.linalg.norm(d, axis=2)


print(f"input coords: min {pos.min():.3f} max {pos.max():.3f} nm (box {np.diag(box)})")
fB, pB = forces(ctx_for(True), pos)
print(f"B read-back coords: min {pB.min():.3f} max {pB.max():.3f}; max |pB - pos| {np.max(np.abs(pB - pos)):.3g} nm")
r0, r1 = pair_dist(pos), pair_dist(pB)
near = r0 < 0.6
print(f"min-image pair distances (r<0.6 nm, {near.sum()//2} pairs): max |r(pB) - r(input)| {np.max(np.abs(r1 - r0)[near]):.3g} nm")
A = ctx_for(False)
fA_in, _ = forces(A, pos)
fA_pB, _ = forces(A, pB)
print(f"A(input) vs B: max|dF| {np.max(np.abs(fA_in - fB)):.3g}")
print(f"A(pB)    vs B: max|dF| {np.max(np.abs(fA_pB - fB)):.3g}")
print(f"A(input) vs A(pB): max|dF| {np.max(np.abs(fA_in - fA_pB)):.3g}")
fA_in2, _ = forces(A, pos)
print(f"A repeat noise: max|dF| {np.max(np.abs(fA_in - fA_in2)):.3g}")
