"""诊断:异步时能量随评估次数累加(runs/20261124T122138 console.log)。同一 Context 连续评估能量,sync / async、
KERNELCRAFT 模块 / abi_probe 模块各看一次,判断是私有能量缓冲没清零,还是某个模块的能量输出本身在累加。"""
import json
import os
import sys

import numpy as np

B = sys.argv[1]
KC = sys.argv[2]
PROBE = sys.argv[3]
PLAN = sys.argv[4]
sys.path.insert(0, os.path.join(B, "cuda", "python"))
import openmm as mm  # noqa: E402
import openmm.unit as u  # noqa: E402

mm.Platform.loadPluginsFromDirectory(os.path.join(B, "cuda", "plugins"))
import molinkforce as mf  # noqa: E402

n = 23558  # DHFR 原子数(计划按它导出)
rng = np.random.default_rng(0)
pos = rng.uniform(0, 6.0, (n, 3))


def run(kind, asyn):
    s = mm.System()
    for _ in range(n):
        s.addParticle(12.0)
    s.setDefaultPeriodicBoxVectors(mm.Vec3(6.2, 0, 0), mm.Vec3(0, 6.2, 0), mm.Vec3(0, 0, 6.2))
    nb = mm.NonbondedForce()  # 参数全 0,只为让 System 成为周期体系(KERNELCRAFT 计划是 pbc 1)
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(0.9)
    for _ in range(n):
        nb.addParticle(0.0, 0.1, 0.0)
    s.addForce(nb)
    f = mf.MOLINKForce("abi.module")
    if kind == "kc":
        f.setModuleLibrary(KC)
        f.setModuleConfig(json.dumps({"plan_file": PLAN}))
        lines = open(PLAN).read().split("\n")
        k0 = next(i for i, ln in enumerate(lines) if ln.startswith("globals "))
        plan_globals = lines[k0 + 1:k0 + 1 + int(lines[k0].split()[1])]
        for g in plan_globals:
            f.addGlobalParameter(g, 10.0)
    else:
        f.setModuleLibrary(PROBE)
        for p in ("k", "x0", "y0", "z0"):
            f.addPerParticleParameter(p)
        for i in range(n):
            f.addParticle([100.0 if i < 50 else 0.0, 0.0, 0.0, 0.0])
    f.setAsyncExecution(asyn)
    s.addForce(f)
    c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "double"})
    c.setPositions(pos * u.nanometer)
    es = []
    for k in range(4):
        st = c.getState(getEnergy=True, getForces=(k % 2 == 0))
        es.append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
    print(f"{kind:5s} async={asyn}: " + ", ".join(f"{e:.10g}" for e in es), flush=True)


def run_groups(asyn):
    s = mm.System()
    for _ in range(n):
        s.addParticle(12.0)
    s.setDefaultPeriodicBoxVectors(mm.Vec3(6.2, 0, 0), mm.Vec3(0, 6.2, 0), mm.Vec3(0, 0, 6.2))
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(0.9)
    for _ in range(n):
        nb.addParticle(0.0, 0.1, 0.0)
    s.addForce(nb)
    lines = open(PLAN).read().split("\n")
    k0 = next(i for i, ln in enumerate(lines) if ln.startswith("globals "))
    plan_globals = lines[k0 + 1:k0 + 1 + int(lines[k0].split()[1])]
    for grp in (1, 2):
        f = mf.MOLINKForce("abi.module")
        f.setModuleLibrary(KC)
        f.setModuleConfig(json.dumps({"plan_file": PLAN}))
        for g in plan_globals:
            f.addGlobalParameter(g, 10.0)
        f.setForceGroup(grp)
        f.setAsyncExecution(asyn)
        s.addForce(f)
    c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "double"})
    c.setPositions(pos * u.nanometer)
    out = []
    for groups in (None, {0}, {1}, {2}, {1, 2}, {1}, None):
        kw = {} if groups is None else {"groups": groups}
        e = c.getState(getEnergy=True, getForces=True, **kw).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        out.append(f"{sorted(groups) if groups else 'all'}={e:.10g}")
    print(f"two forces async={asyn}: " + ", ".join(out), flush=True)


for asyn in (False, True):
    run_groups(asyn)
