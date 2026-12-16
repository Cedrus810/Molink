"""P4 共享边冒烟计时(2026-12-16):每步 ms。同一进程、同一 GPU、CUDA mixed,只有被测的力(另加参数全 0 的 NonbondedForce,
供 OpenMM 建邻居表)。体系 cubic 水 306 原子,pair_mlp,Verlet 0.5 fs。
  X1  一个按边压实模型(自己挑边)
  Y1  edge_builder + 一个 shared_edges 模型
  X2  同一个 Force 挂两个按边压实模型(邻居表去重,各自挑边)
  Y2  edge_builder + 两个 shared_edges 模型(共用一份边表)
  Y2c 同 Y2,setConcurrentModules(true)
各配置一个 Context,交替 R 轮,每轮 STEPS 步。用法:bench.py <jax_mlp.so> <edge_builder.so> <exp dir> <steps> <rounds> <out.json>"""
import json
import os
import sys
import time

import numpy as np
import openmm as mm

mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
import molinkforce  # noqa: E402

JAX_LIB, EB_LIB, HERE = sys.argv[1], sys.argv[2], sys.argv[3]
STEPS, ROUNDS, OUT = int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
PLUGIN = os.environ["MOLINK_PJRT_PLUGIN"]
c = np.load("/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
SYM, BOX = [str(x) for x in c["cubic/sym"]], c["cubic/box"]
N = len(SYM)
POS = np.load("/home/ruigengji/molink/experiments/2026-11-19_dpa4_openmm/inputs/cubic_pos.npy")


def jcfg(d):
    return json.dumps({"plugin": PLUGIN, "executable": os.path.join(HERE, d, "model.pjrt"),
                       "meta": os.path.join(HERE, d, "meta.json")})


def make(kind):
    s = mm.System()
    for x in SYM:
        s.addParticle({"H": 1.008, "O": 15.999}[x])
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(0.6)
    for _ in SYM:
        nb.addParticle(0.0, 0.1, 0.0)
    s.addForce(nb)
    f = molinkforce.MOLINKForce("abi.module")
    if kind.startswith("X"):
        f.setModuleLibrary(JAX_LIB)
        f.setModuleConfig(jcfg("x_compact"))
        f.addNeighborList("nl", list(range(N)), [], 0.5)
        if kind == "X2":
            m = f.addModule(JAX_LIB, jcfg("x_compact"))
            f.addNeighborList("nl", list(range(N)), [], 0.5, m)
    else:
        f.setModuleLibrary(EB_LIB)
        f.setModuleConfig(json.dumps({"rcut_nm": 0.5, "capacity": 9000, "edges": "edges", "count": "ecount"}))
        f.addNeighborList("nl", list(range(N)), [], 0.5)
        f.addSharedBuffer("edges", "int32", 18000)
        f.addSharedBuffer("ecount", "int32", 2)
        f.addModuleOutput("edges", 0)
        f.addModuleOutput("ecount", 0)
        f.setModuleProducesForces(0, False)
        for _ in range(1 if kind == "Y1" else 2):
            m = f.addModule(JAX_LIB, jcfg("y_shared"))
            f.addModuleInput("edges", m)
            f.addModuleInput("ecount", m)
        f.setConcurrentModules(kind == "Y2c")
    s.addForce(f)
    ctx = mm.Context(s, mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPositions(POS)
    ctx.setVelocitiesToTemperature(300.0, 1)
    ctx.getIntegrator().step(200)  # 预热
    ctx.getState(getEnergy=True)
    return ctx


kinds = ["X1", "Y1", "X2", "Y2", "Y2c"]
ctxs = {k: make(k) for k in kinds}
res = {"steps": STEPS, "rounds": ROUNDS, "ms_per_step": {k: [] for k in kinds}}
for _ in range(ROUNDS):
    for k in kinds:
        t0 = time.perf_counter()
        ctxs[k].getIntegrator().step(STEPS)
        ctxs[k].getState(getEnergy=True)
        res["ms_per_step"][k].append(1e3 * (time.perf_counter() - t0) / STEPS)
for k, v in res["ms_per_step"].items():
    print(f"{k:4s} ms/step: " + " ".join(f"{x:.4f}" for x in v) + f"   median {np.median(v):.4f}")
json.dump(res, open(OUT, "w"), indent=1)
