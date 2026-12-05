"""B2-5 OpenMM 端(openmm_dev 进程,不 import jax):cueq 探针模型经正式路径 JaxForce -> MOLINKForce -> jax_mlp 模块算力。
照 experiments/2026-11-25_jaxmlp_base/pair_mlp_gpu.py:
  单点:cubic / md 两个构型,各建 3 个 Context(mixed),3 次之差作噪声;同一进程先后 create 7 次(含闭环),
        也就检验了重复回放 plan、重复注册 uniform_1d_cuda;
  闭环:cubic 起,LangevinMiddle 300 K、1/ps、0.5 fs、种子 2026,500 步,每 100 步存坐标与力(邻居表随坐标更新)。
参照与判据在 cueq_ref.py(openmm_dev_cueq,CPU)。
用法:cueq_gpu.py <model_dir> <libmolink_jax_mlp.so> <out.npz>;环境变量 MOLINK_PJRT_PLUGIN、OPENMM_KOKKOS_PLUGIN_DIR。
"""
import os
import sys
import time

import numpy as np
import openmm as mm
import openmm.unit as u

from molink.jaxmlp.force import JaxForce, ensure_neighbor_source

MDIR, LIB, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
KJ, KJNM = u.kilojoule_per_mole, u.kilojoule_per_mole / u.nanometer
cuda = mm.Platform.getPlatformByName("CUDA")
c = np.load(os.path.join(PHASEA, "cfg.npz"))
o = np.load(os.path.join(PHASEA, "omm.npz"))
sym = [str(x) for x in c["cubic/sym"]]
box = c["cubic/box"]


def system():
    s = mm.System()
    for x in sym:
        s.addParticle({"H": 1.008, "O": 15.999}[x])
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ensure_neighbor_source(s, 0.5, periodic=True)  # 零参数 NonbondedForce,只为邻居表
    s.addForce(JaxForce(MDIR, module=LIB, force_group=1))
    return s


def g1(ctx):
    st = ctx.getState(getEnergy=True, getForces=True, getPositions=True, groups={1})
    return (st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM)),
            np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer)))


save = {"box": box}
for tag, pos in (("cubic", c["cubic/pos"]), ("md", o["md/pos"])):
    for k in range(3):
        t = time.perf_counter()
        ctx = mm.Context(system(), mm.VerletIntegrator(0.0005), cuda, {"Precision": "mixed"})
        t_ctx = time.perf_counter() - t
        ctx.setPositions(pos)
        e, f, x = g1(ctx)
        save[f"{tag}/E{k}"], save[f"{tag}/F{k}"], save[f"{tag}/x{k}"] = e, f, x
        print(f"single {tag} context {k}: E {e:.10g}, Context() {t_ctx:.2f} s", flush=True)
        del ctx

integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.0005 * u.picoseconds)
integ.setRandomNumberSeed(2026)
ctx = mm.Context(system(), integ, cuda, {"Precision": "mixed"})
ctx.setPositions(c["cubic/pos"])
ctx.setVelocitiesToTemperature(300 * u.kelvin, 2026)
t_loop = time.perf_counter()
for step in range(100, 501, 100):
    integ.step(100)
    e, f, x = g1(ctx)
    save[f"loop{step}/E"], save[f"loop{step}/F"], save[f"loop{step}/x"] = e, f, x
    print(f"loop step {step}: E {e:.10g}, max|F| {np.abs(f).max():.4g}", flush=True)
print(f"loop wall {(time.perf_counter() - t_loop) / 500 * 1e3:.3f} ms/step (500 steps incl. 5 state reads)", flush=True)
print(f"jax imported in MD process: {'jax' in sys.modules}", flush=True)
save["jax_imported"] = "jax" in sys.modules
np.savez(OUT, **save)
print("saved", OUT, flush=True)
