"""nsys 取证用:cueq 臂建 Context、跑 50 步 Verlet(openmm_dev,不 import jax)。用法:nsys_run.py <model_dir> <lib>"""
import sys
import numpy as np
import openmm as mm
import openmm.unit as u
from molink.jaxmlp.force import JaxForce, ensure_neighbor_source, read_meta
M, LIB = sys.argv[1:3]
c = np.load("/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
sym = [str(x) for x in c["cubic/sym"]]
s = mm.System()
for x in sym:
    s.addParticle({"H": 1.008, "O": 15.999}[x])
s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in c["cubic/box"]])
ensure_neighbor_source(s, float(read_meta(M)["rcut_nm"]), periodic=True)
s.addForce(JaxForce(M, module=LIB, force_group=1))
integ = mm.VerletIntegrator(0.0005)
ctx = mm.Context(s, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
ctx.setPositions(c["cubic/pos"])
ctx.setVelocitiesToTemperature(300 * u.kelvin, 2026)
integ.step(50)
print("E", ctx.getState(getEnergy=True).getPotentialEnergy(), "jax imported:", "jax" in sys.modules)
