"""2448 原子 pair_mlp:OpenMM 邻居表(NonbondedForce cutoff 0.5、d_max 0.5)实际给出的候选对数,定按边压实导出的 C。
MOLINK_JAX_MLP_COUNTS=1 时 jax_mlp 每步同步读回对数,destroy 时打印最大值(stderr)。1000 步 Verlet 0.5 fs,300 K。
用法:probe_counts.py <jax_mlp.so> <model dir>"""
import json
import os
import sys

import numpy as np
import openmm as mm

mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
import molinkforce  # noqa: E402

LIB, MD = sys.argv[1], sys.argv[2]
H = os.path.dirname(os.path.abspath(__file__))
pos, box = np.load(os.path.join(H, "big_pos.npy")), np.load(os.path.join(H, "big_box.npy"))
sym = [str(s) for s in np.load(os.path.join(H, "cfg.npz"))["big/sym"]]
s = mm.System()
for x in sym:
    s.addParticle({"H": 1.008, "O": 15.999}[x])
s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
nb = mm.NonbondedForce()
nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
nb.setCutoffDistance(0.5)
for _ in sym:
    nb.addParticle(0.0, 0.1, 0.0)
s.addForce(nb)
f = molinkforce.MOLINKForce("abi.module")
f.setModuleLibrary(LIB)
f.setModuleConfig(json.dumps({"plugin": os.environ["MOLINK_PJRT_PLUGIN"], "executable": os.path.join(MD, "model.pjrt"),
                              "meta": os.path.join(MD, "meta.json")}))
f.addNeighborList("nl", list(range(len(sym))), [], 0.5)
s.addForce(f)
ctx = mm.Context(s, mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
ctx.setPositions(pos)
ctx.setVelocitiesToTemperature(300.0, 1)
ctx.getIntegrator().step(1000)
print("E after 1000 steps", ctx.getState(getEnergy=True).getPotentialEnergy())
del ctx
