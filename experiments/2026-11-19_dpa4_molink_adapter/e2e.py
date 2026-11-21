"""端到端：经 MOLINK 的 manifest + 实例配置 + molink.forces.attach 建 DeepmdForce，与直接手写构建比（真 GPU）。

用户 2026-11-19：对"要我开始写 DeepmdForce 接入 MOLINK 的那一层吗？"答"可以"。
环境 openmm_dpa4c（只运行）；molink 未安装，从仓库根导入；openmm_nativeml 由 builder 的默认路径导入。
体系：phaseA md 构型（306 原子水，立方 1.5 nm），mixed，无 NonbondedForce（单点参照可直接用 deepmd 参照，见 coexist RESULTS §2）。
"""
import os
import sys
import time

sys.path.insert(0, "/home/ruigengji/molink")
import numpy as np  # noqa: E402
import openmm as mm  # noqa: E402
import openmm.unit as u  # noqa: E402

from molink.forces import attach  # noqa: E402
from molink.manifest import load_manifest  # noqa: E402

PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
PT2 = os.environ.get("DPA4_PT2", "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-20_dpa4_triton_levels/frozen_dpa4_mini_graph_t2.pt2")
MANIFEST = "/home/ruigengji/molink/molink/forces/manifests/dpa4_deepmd.yaml"
KJ = u.kilojoule_per_mole
KJNM = u.kilojoule_per_mole / u.nanometer

c = np.load(f"{PHASEA}/cfg.npz")
o = np.load(f"{PHASEA}/omm.npz")
ref = np.load(f"{PHASEA}/ref.npz")
sym = [str(s) for s in c["cubic/sym"]]
box = c["cubic/box"]
pos = o["md/pos"]
cuda = mm.Platform.getPlatformByName("CUDA")


def base_system():
    s = mm.System()
    for x in sym:
        s.addParticle({"H": 1.008, "O": 15.999}.get(x, 12.0))
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
    return s


def context(s):
    ctx = mm.Context(s, mm.VerletIntegrator(0.0005), cuda, {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
    ctx.setPositions([mm.Vec3(*p) for p in pos])
    return ctx


def ef(ctx, g):
    st = ctx.getState(getEnergy=True, getForces=True, groups={g})
    return st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM))


m = load_manifest(MANIFEST)
inst = {"model": PT2, "symbols": sym, "charge": 0, "multiplicity": 1, "periodic": True, "force_group": 2}
s_mol = base_system()
idx = attach(s_mol, m, inst)
print(f"attached via molink: force indices {idx}, type {type(s_mol.getForce(idx[0])).__name__}, "
      f"group {s_mol.getForce(idx[0]).getForceGroup()}", flush=True)

import openmm_nativeml as nml  # noqa: E402  已由 builder 导入
s_dir = base_system()
d = nml.DeepmdForce(PT2, sym, charge=0, multiplicity=1, periodic=True)
d.setForceGroup(2)
s_dir.addForce(d)

er, fr = float(ref["md/E"]), ref["md/F"]
c_mol, c_dir = context(s_mol), context(s_dir)
e1, f1 = ef(c_mol, 2)
e1b, f1b = ef(c_mol, 2)
e2, f2 = ef(c_dir, 2)
print(f"[single] molink-attached vs deepmd ref: |dE| {abs(e1 - er):.3g} max|dF| {np.max(np.abs(f1 - fr)):.3g}", flush=True)
print(f"[single] direct          vs deepmd ref: |dE| {abs(e2 - er):.3g} max|dF| {np.max(np.abs(f2 - fr)):.3g}", flush=True)
print(f"[single] molink vs direct: |dE| {abs(e1 - e2):.3g} max|dF| {np.max(np.abs(f1 - f2)):.3g}; "
      f"molink repeat |dE| {abs(e1b - e1):.3g} max|dF| {np.max(np.abs(f1b - f1)):.3g}", flush=True)

for name, ctx in (("molink", c_mol), ("direct", c_dir)):
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 2026)
    integ = ctx.getIntegrator()
    integ.step(20)
    ctx.getState(getEnergy=True)
    t0 = time.perf_counter()
    integ.step(100)
    e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ)
    print(f"[md] {name}: {(time.perf_counter() - t0) * 10:.2f} ms/step, final PE {e:.3f}, finite {bool(np.isfinite(e))}",
          flush=True)

try:
    attach(base_system(), m, dict(inst, symbols=sym[:-1]))
    print("[error path] FAIL: wrong symbol count accepted")
except ValueError as e:
    print(f"[error path] wrong symbol count -> {type(e).__name__}: {e}")
