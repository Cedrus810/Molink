"""cueq 臂的启动与稳态计时(openmm_dev,不 import jax):首个 Context 耗时、预热 100 步、3 × 300 步 Verlet 0.5 fs。
用法:time_cueq.py <model_dir> <lib>"""
import sys, time
import numpy as np, openmm as mm, openmm.unit as u
from molink.jaxmlp.force import JaxForce, ensure_neighbor_source, read_meta
M, LIB = sys.argv[1:3]
c = np.load("/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
s = mm.System()
for x in c["cubic/sym"]:
    s.addParticle({"H": 1.008, "O": 15.999}[str(x)])
s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in c["cubic/box"]])
ensure_neighbor_source(s, float(read_meta(M)["rcut_nm"]), periodic=True)
s.addForce(JaxForce(M, module=LIB, force_group=1))
t = time.perf_counter()
integ = mm.VerletIntegrator(0.0005)
ctx = mm.Context(s, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
ctx.setPositions(c["cubic/pos"])
e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
t_ctx = time.perf_counter() - t
ctx.setVelocitiesToTemperature(300 * u.kelvin, 2026)
integ.step(100); ctx.getState(getPositions=True)
r = []
for _ in range(3):
    t = time.perf_counter(); integ.step(300); ctx.getState(getPositions=True); r.append((time.perf_counter() - t) / 300 * 1e3)
print(f"E0 {e0!r} context+first_eval {t_ctx:.2f} s  ms/step {' '.join(f'{x:.3f}' for x in r)} median {np.median(r):.3f}", flush=True)
