"""MACE-OFF24 medium 经 JaxForce -> MOLINKForce -> jax_mlp 模块在 OpenMM 里算(openmm_dev,不 import jax)。
  单点:cubic / md 各 3 个 Context(mixed)
  能量噪声:cubic / md 各 5 个 Context × 20 次求值(每次 getState 重算)
  闭环:cubic 起,LangevinMiddle 300 K、1/ps、0.5 fs、种子 2026,500 步,每 100 步存坐标与力
  冒烟计时:Verlet 0.5 fs,预热 20 步,100 步 × 3 轮(只是 2080 Ti 上的参考值,不是正式计时)
用法:mace_gpu.py <model_dir> <libmolink_jax_mlp.so> <out.npz>;环境变量 MOLINK_PJRT_PLUGIN、OPENMM_KOKKOS_PLUGIN_DIR。
"""
import os
import sys
import time

import numpy as np
import openmm as mm
import openmm.unit as u

from molink.jaxmlp.force import JaxForce, ensure_neighbor_source, read_meta

MDIR, LIB, OUT = sys.argv[1:4]
PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
KJ, KJNM = u.kilojoule_per_mole, u.kilojoule_per_mole / u.nanometer
cuda = mm.Platform.getPlatformByName("CUDA")
c = np.load(os.path.join(PHASEA, "cfg.npz"))
o = np.load(os.path.join(PHASEA, "omm.npz"))
sym = [str(x) for x in c["cubic/sym"]]
box = c["cubic/box"]
RCUT = float(read_meta(MDIR)["rcut_nm"])
MASS = {"H": 1.008, "O": 15.999}


def context(integ):
    s = mm.System()
    for x in sym:
        s.addParticle(MASS[x])
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ensure_neighbor_source(s, RCUT, periodic=True)
    s.addForce(JaxForce(MDIR, module=LIB, force_group=1))
    return mm.Context(s, integ, cuda, {"Precision": "mixed"})


def g1(ctx, forces=True):
    st = ctx.getState(getEnergy=True, getForces=forces, getPositions=forces, groups={1})
    e = st.getPotentialEnergy().value_in_unit(KJ)
    if not forces:
        return e
    return e, np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM)), \
        np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer))


save = {"box": box}
for tag, pos in (("cubic", c["cubic/pos"]), ("md", o["md/pos"])):
    for k in range(3):
        t = time.perf_counter()
        ctx = context(mm.VerletIntegrator(0.0005))
        t_ctx = time.perf_counter() - t
        ctx.setPositions(pos)
        e, f, x = g1(ctx)
        save[f"{tag}/E{k}"], save[f"{tag}/F{k}"], save[f"{tag}/x{k}"] = e, f, x
        print(f"single {tag} context {k}: E {e:.6f} kJ/mol, max|F| {np.abs(f).max():.4g}, Context() {t_ctx:.2f} s", flush=True)
        del ctx
    vals = []
    for k in range(5):
        ctx = context(mm.VerletIntegrator(0.0005))
        ctx.setPositions(pos)
        vals += [g1(ctx, forces=False) for _ in range(20)]
        del ctx
    save[f"{tag}/spread_E"] = np.asarray(vals)
    print(f"spread {tag}: {len(set(vals))} distinct values over {len(vals)}, range {max(vals) - min(vals):.3e} kJ/mol",
          flush=True)

integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.0005 * u.picoseconds)
integ.setRandomNumberSeed(2026)
ctx = context(integ)
ctx.setPositions(c["cubic/pos"])
ctx.setVelocitiesToTemperature(300 * u.kelvin, 2026)
for step in range(100, 501, 100):
    integ.step(100)
    e, f, x = g1(ctx)
    save[f"loop{step}/E"], save[f"loop{step}/F"], save[f"loop{step}/x"] = e, f, x
    print(f"loop step {step}: E {e:.6f}, max|F| {np.abs(f).max():.4g}", flush=True)
del ctx

integ = mm.VerletIntegrator(0.0005)
ctx = context(integ)
ctx.setPositions(c["cubic/pos"])
ctx.setVelocitiesToTemperature(300 * u.kelvin, 2026)
integ.step(20)
ctx.getState(getEnergy=True)
rounds = []
for _ in range(3):
    t = time.perf_counter()
    integ.step(100)
    ctx.getState(getEnergy=True)  # 同步
    rounds.append((time.perf_counter() - t) / 100 * 1e3)
save["timing_ms_per_step"] = np.asarray(rounds)
print(f"timing Verlet 0.5 fs: {', '.join(f'{r:.3f}' for r in rounds)} ms/step (median {np.median(rounds):.3f})", flush=True)
save["jax_imported"] = "jax" in sys.modules
print(f"jax imported in MD process: {save['jax_imported']}", flush=True)
np.savez(OUT, **save)
print("saved", OUT, flush=True)
