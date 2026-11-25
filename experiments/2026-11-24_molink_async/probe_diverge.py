"""诊断 3:async 与 sync 的轨迹从哪一步开始分叉(runs/20261124T124007:loadCheckpoint + 100 步后分叉,sync vs sync2 不分叉)。
DHFR + 只挂 KERNELCRAFT 的 MOLINKForce(group 2),sync / async 两个 Context(double, DeterministicForces),逐步比坐标;
另一条不做 checkpoint,直接走 600 步。"""
import copy
import json
import os
import sys

import numpy as np

MOLINK = "/home/ruigengji/molink"
OMES = "/home/ruigengji/openmm-ES"
sys.path[:0] = [os.path.join(OMES, "src"), MOLINK, os.path.join(MOLINK, "compiler"),
                os.path.join(MOLINK, "experiments/2026-11-22_mb_real_multimodule")]
import openmm as mm  # noqa: E402
import openmm.app as app  # noqa: E402
import openmm.unit as u  # noqa: E402
import openmmtools  # noqa: E402
from om_sampling.runtime.molink_force import PathAMolink, molinkforce  # noqa: E402
from om_sampling.spec import config_from_dict  # noqa: E402
from kernelcraft.runtime import force_region  # noqa: E402
from mb_real import copy_module, dhfr_cv_config, kc_spec  # noqa: E402

KC, OUT = sys.argv[1], sys.argv[2]
MODE = sys.argv[3] if len(sys.argv) > 3 else "kc"  # kc | geom
LISTS = True  # ost 用 OpenMM 邻居表(hydration / Steinhardt)
mf = molinkforce()
data = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
prm = app.AmberPrmtopFile(os.path.join(data, "JAC.prmtop"))
crd = app.AmberInpcrdFile(os.path.join(data, "JAC.inpcrd"))
pos = np.array(crd.positions.value_in_unit(u.nanometer))
bv = crd.boxVectors.value_in_unit(u.nanometer)
box = np.array([bv[0].x, bv[1].y, bv[2].z])
spec, gmap = kc_spec(prm, pos, box, len(pos), 8, 8)
r = force_region.export(copy.deepcopy(spec), fuse=True, globals_map=gmap)
plan = os.path.join(OUT, "plan_diverge.txt")
force_region.write_module_plan(r, plan)
cvs, biases, _ = dhfr_cv_config(prm, pos, 4)
cfg = config_from_dict({"system": {"loader": "amber", "prmtop": os.path.join(data, "JAC.prmtop"),
                                   "crd": os.path.join(data, "JAC.inpcrd")}, "cvs": cvs, "biases": biases, "run": {}})
kc_globals = [(g, next(q["default"] for q in r["params"] if q["global"] == k)) for k, g in enumerate(r["globals"])]


def kcf(group, asyn):
    f = mf.MOLINKForce("abi.module")
    f.setModuleLibrary(KC)
    f.setModuleConfig(json.dumps({"plan_file": plan}))
    for g, d in kc_globals:
        f.addGlobalParameter(g, d)
    f.setForceGroup(group)
    f.setAsyncExecution(asyn)
    return f


PROBE = os.path.join(os.environ.get("B", "/home/ruigengji/molink/projects/openmm-kokkos/build/async-20261124T124007"), "abi_probe/libmolink_abi_probe_cuda.so")


def ctx(asyn):
    s = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    if MODE == "probe":  # 绝对坐标的谐和约束(不做最小镜像):坐标差一个盒长立刻看得出来
        f = mf.MOLINKForce("abi.module")
        f.setModuleLibrary(PROBE)
        f.addGlobalParameter("scale", 1.0)
        for q in ("k", "x0", "y0", "z0"):
            f.addPerParticleParameter(q)
        for i in range(len(pos)):
            f.addParticle([1.0, 0.0, 0.0, 0.0])
        f.setForceGroup(4)
        f.setAsyncExecution(asyn)
        s.addForce(f)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261124)
        c = mm.Context(s, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "double", "DeterministicForces": "true"})
        c.setPeriodicBoxVectors(*bv)
        c.setPositions(pos * u.nanometer)
        return c, integ
    if MODE == "full":  # 与 async_real.py 同构:合并 Force(KERNELCRAFT + ost)+ 第二个 KERNELCRAFT Force
        geom = PathAMolink(cfg.cvs, cfg.biases, s, prm.topology, force_group=3, readout_device="cpu",
                           hydration_neighbor_list=LISTS, steinhardt_neighbor_list=LISTS)
        merged = kcf(1, asyn)
        copy_module(geom.force, merged)
        g3 = [i for i in range(s.getNumForces()) if s.getForce(i).getForceGroup() == 3]
        s.removeForce(g3[0])
        s.addForce(merged)
        s.addForce(kcf(2, asyn))
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261124)
        c = mm.Context(s, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "double", "DeterministicForces": "true"})
        c.setPeriodicBoxVectors(*bv)
        c.setPositions(pos * u.nanometer)
        return c, integ
    if MODE == "geom":
        geom = PathAMolink(cfg.cvs, cfg.biases, s, prm.topology, force_group=3, readout_device="cpu",
                           hydration_neighbor_list=LISTS, steinhardt_neighbor_list=LISTS)
        geom.force.setAsyncExecution(asyn)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261124)
        c = mm.Context(s, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "double", "DeterministicForces": "true"})
        c.setPeriodicBoxVectors(*bv)
        c.setPositions(pos * u.nanometer)
        return c, integ
    for grp in ((1, 2) if MODE == "kc2" else (2,)):  # kc2: 两个 KERNELCRAFT Force 同时异步(两条侧流)
        f = mf.MOLINKForce("abi.module")
        f.setModuleLibrary(KC)
        f.setModuleConfig(json.dumps({"plan_file": plan}))
        for g, d in kc_globals:
            f.addGlobalParameter(g, d)
        f.setForceGroup(grp)
        f.setAsyncExecution(asyn)
        s.addForce(f)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261124)
    c = mm.Context(s, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "double", "DeterministicForces": "true"})
    c.setPeriodicBoxVectors(*bv)
    c.setPositions(pos * u.nanometer)
    return c, integ


def P(c):
    return np.array(c.getState(getPositions=True).getPositions().value_in_unit(u.nanometer))


def walk(label, nsteps, checkpoint_at=None, param_at=None):
    (cs, isy), (ca, ias) = ctx(False), ctx(True)
    gk = "h_kappa_hyd"
    for k in range(1, nsteps + 1):
        if param_at is not None and k == param_at:
            for c in (cs, ca):
                c.setParameter("kd0", 3.0 * c.getParameter("kd0"))
                if MODE in ("full", "geom"):
                    c.setParameter(gk, 4.0 * c.getParameter(gk))
        isy.step(1)
        ias.step(1)
        if checkpoint_at is not None and k == checkpoint_at:
            cks, cka = cs.createCheckpoint(), ca.createCheckpoint()
            isy.step(5)
            ias.step(5)
            cs.loadCheckpoint(cks)
            ca.loadCheckpoint(cka)
            for groups in (GORDER if "GORDER" in globals() else (None, {0}, {1}, {2}, None)):
                kw = {} if groups is None else {"groups": groups}
                fs = np.array(cs.getState(getForces=True, **kw).getForces().value_in_unit(u.kilojoule_per_mole / u.nanometer))
                fa = np.array(ca.getState(getForces=True, **kw).getForces().value_in_unit(u.kilojoule_per_mole / u.nanometer))
                print(f"{label}: after load, groups {sorted(groups) if groups else 'all'}: force components differing "
                      f"{int(np.count_nonzero(fs != fa))}, max|dF| {np.abs(fs - fa).max():.3g}", flush=True)
        nd = int(np.count_nonzero(P(cs) != P(ca)))
        if nd:
            print(f"{label}: first divergence after step {k}: {nd} components", flush=True)
            return
    print(f"{label}: no divergence in {nsteps} steps", flush=True)


if MODE == "full":
    walk("full plain", 600)
    walk("full setParameter at 200", 600, param_at=200)
    walk("full setParameter at 200 + checkpoint at 250", 600, checkpoint_at=250, param_at=200)
elif MODE == "full2":  # 拆开:只有 checkpoint(重排之后) / setParameter 之后、重排之前的 checkpoint
    MODE = "full"
    walk("full checkpoint at 260 (no setParameter)", 280, checkpoint_at=260)
    walk("full setParameter at 10 + checkpoint at 20", 60, checkpoint_at=20, param_at=10)
elif MODE == "probe250":
    GORDER = ({4}, {0}, None, None)
    MODE = "probe"
    walk("abi_probe checkpoint at 250", 252, checkpoint_at=250)
elif MODE == "split250":  # ost 单独在 250;全配置关邻居表在 250
    GORDER = ({3}, {0}, None, None)
    MODE = "geom"
    walk("geom checkpoint at 250", 252, checkpoint_at=250)
    GORDER = ({1}, {2}, {0}, None)
    MODE = "full"
    LISTS = False
    walk("full no neighbor lists, checkpoint at 250", 252, checkpoint_at=250)
elif MODE in ("full4", "full5"):  # 读回后逐组比力;full5 先单独算 MOLINK 的组
    if MODE == "full5":
        GORDER = ({1}, {2}, {0}, None, None)
    MODE = "full"
    walk("full checkpoint at 250", 252, checkpoint_at=250)
elif MODE == "full3":  # 对照:同为 250 不改参数 / 改参数但 260
    MODE = "full"
    walk("full checkpoint at 250 (no setParameter)", 270, checkpoint_at=250)
    walk("full setParameter at 200 + checkpoint at 260", 280, checkpoint_at=260, param_at=200)
else:
    walk(f"{MODE} plain", 600)
    walk(f"{MODE} checkpoint at 20", 120, checkpoint_at=20)
