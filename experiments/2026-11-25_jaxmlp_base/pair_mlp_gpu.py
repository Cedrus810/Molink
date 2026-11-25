"""任务 2 第 5 步 A 段(180 GPU,进程里不 import jax):pair_mlp 经通用 jax_mlp 模块在真 OpenMM 里算力,存下 OpenMM 读回的坐标与力,
由 pair_mlp_ref.py(CPU,有 jax)算参照、判。
  单点:cubic / md 两个构型,各建 3 个 Context(mixed;JAX 路 GPU 结果运行间不逐位相同,3 次的两两差作噪声);
  闭环:cubic 起,LangevinMiddle 300 K、1/ps、0.5 fs、种子 2026,500 步,每 100 步存一次坐标与力
        (只验证"GPU 算得和参照一样",轨迹不要求有物理意义;对数超过容量会报错停下)。
用法:pair_mlp_gpu.py <model_dir> <jax_mlp.so> <out.npz>
"""
import json
import os
import sys

import numpy as np
import openmm as mm
import openmm.unit as u

mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
import molinkforce  # noqa: E402

MDIR, LIB, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
PLUGIN = os.environ["MOLINK_PJRT_PLUGIN"]
PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
KJ, KJNM = u.kilojoule_per_mole, u.kilojoule_per_mole / u.nanometer
cuda = mm.Platform.getPlatformByName("CUDA")
meta = json.load(open(os.path.join(MDIR, "meta.json")))
c = np.load(os.path.join(PHASEA, "cfg.npz"))
o = np.load(os.path.join(PHASEA, "omm.npz"))
sym = [str(x) for x in c["cubic/sym"]]
box = c["cubic/box"]


def system():
    s = mm.System()
    for x in sym:
        s.addParticle({"H": 1.008, "O": 15.999}[x])
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    nb = mm.NonbondedForce()  # 参数全 0,只为让 OpenMM 建邻居表(cutoff 0.6 ≥ 模型截断 0.5)
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(0.6)
    for _ in sym:
        nb.addParticle(0.0, 0.1, 0.0)
    s.addForce(nb)
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(LIB)
    f.setModuleConfig(json.dumps({"plugin": PLUGIN, "executable": os.path.join(MDIR, "model.pjrt"),
                                  "meta": os.path.join(MDIR, "meta.json")}))
    f.addNeighborList("pairs", list(range(len(sym))), [], meta["rcut_nm"])
    f.setForceGroup(1)
    s.addForce(f)
    return s


def g1(ctx):
    st = ctx.getState(getEnergy=True, getForces=True, getPositions=True, groups={1})
    return (st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM)),
            np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer)))


save = {"box": box}
for tag, pos in (("cubic", c["cubic/pos"]), ("md", o["md/pos"])):
    for k in range(3):
        ctx = mm.Context(system(), mm.VerletIntegrator(0.0005), cuda, {"Precision": "mixed"})
        ctx.setPositions(pos)
        e, f, x = g1(ctx)
        save[f"{tag}/E{k}"], save[f"{tag}/F{k}"], save[f"{tag}/x{k}"] = e, f, x
        print(f"single {tag} context {k}: E {e:.10g}", flush=True)
        del ctx

integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.0005 * u.picoseconds)
integ.setRandomNumberSeed(2026)
ctx = mm.Context(system(), integ, cuda, {"Precision": "mixed"})
ctx.setPositions(c["cubic/pos"])
ctx.setVelocitiesToTemperature(300 * u.kelvin, 2026)
import time  # noqa: E402
t_loop = time.perf_counter()
for step in range(100, 501, 100):
    integ.step(100)
    e, f, x = g1(ctx)
    save[f"loop{step}/E"], save[f"loop{step}/F"], save[f"loop{step}/x"] = e, f, x
    print(f"loop step {step}: E {e:.10g}, max|F| {np.abs(f).max():.4g}", flush=True)
print(f"loop wall {(time.perf_counter() - t_loop) / 500 * 1e3:.3f} ms/step (500 steps incl. 5 state reads)", flush=True)
np.savez(OUT, **save)
print("saved", OUT, flush=True)
