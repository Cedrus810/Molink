"""诊断 2:在 async_real.py 的真实体系(DHFR PME)里隔离能量累加。变体:
  A  DHFR PME + 只挂 KERNELCRAFT 的 MOLINKForce(group 2, async)
  B  A + 合并 Force(group 1, async;KERNELCRAFT + ost_geom_bias,含邻居表)
  C  B 但合并 Force 同步、group 2 异步
每个变体连续评估:all, {2}, {2}, {2}, all(double)。"""
import copy
import json
import os
import sys
import time

import numpy as np

MOLINK = "/home/ruigengji/molink"
OMES = "/home/ruigengji/openmm-ES"
sys.path[:0] = [os.path.join(OMES, "src"), MOLINK, os.path.join(MOLINK, "compiler"),
                os.path.join(MOLINK, "experiments/2026-11-22_mb_real_multimodule")]
import openmm as mm  # noqa: E402
import openmm.app as app  # noqa: E402
import openmm.unit as u  # noqa: E402
import openmmtools  # noqa: E402
from om_sampling.spec import config_from_dict  # noqa: E402
from om_sampling.runtime.molink_force import PathAMolink, molinkforce  # noqa: E402
from kernelcraft.runtime import force_region  # noqa: E402
from mb_real import copy_module, dhfr_cv_config, kc_spec  # noqa: E402

KC = sys.argv[1]
OUT = sys.argv[2]
mf = molinkforce()
data = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
prm = app.AmberPrmtopFile(os.path.join(data, "JAC.prmtop"))
crd = app.AmberInpcrdFile(os.path.join(data, "JAC.inpcrd"))
pos = np.array(crd.positions.value_in_unit(u.nanometer))
bv = crd.boxVectors.value_in_unit(u.nanometer)
box = np.array([bv[0].x, bv[1].y, bv[2].z])
cvs, biases, _ = dhfr_cv_config(prm, pos, 4)
cfg = config_from_dict({"system": {"loader": "amber", "prmtop": os.path.join(data, "JAC.prmtop"),
                                   "crd": os.path.join(data, "JAC.inpcrd")}, "cvs": cvs, "biases": biases, "run": {}})
spec, gmap = kc_spec(prm, pos, box, len(pos), 8, 8)
r = force_region.export(copy.deepcopy(spec), fuse=True, globals_map=gmap)
plan = os.path.join(OUT, "plan_probe2.txt")
force_region.write_module_plan(r, plan)
kc_globals = [(g, next(q["default"] for q in r["params"] if q["global"] == k)) for k, g in enumerate(r["globals"])]


def kc_force(group, asyn):
    f = mf.MOLINKForce("abi.module")
    f.setModuleLibrary(KC)
    f.setModuleConfig(json.dumps({"plan_file": plan}))
    for g, d in kc_globals:
        f.addGlobalParameter(g, d)
    f.setForceGroup(group)
    f.setAsyncExecution(asyn)
    return f


def variant(name, merged_async, method=None, props=None):
    s = prm.createSystem(nonbondedMethod=method or app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    if merged_async is not None:
        geom = PathAMolink(cfg.cvs, cfg.biases, s, prm.topology, force_group=3, readout_device="cpu",
                           hydration_neighbor_list=True, steinhardt_neighbor_list=True)
        merged = kc_force(1, merged_async)
        copy_module(geom.force, merged)
        g3 = [i for i in range(s.getNumForces()) if s.getForce(i).getForceGroup() == 3]
        s.removeForce(g3[0])
        s.addForce(merged)
    s.addForce(kc_force(2, True))
    c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), dict({"Precision": "double"}, **(props or {})))
    c.setPeriodicBoxVectors(*bv)
    c.setPositions(pos * u.nanometer)
    out = []
    for groups in (None, {2}, {2}, {2}, None):
        kw = {} if groups is None else {"groups": groups}
        e = c.getState(getEnergy=True, getForces=True, **kw).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        out.append(f"{sorted(groups) if groups else 'all'}={e:.10g}")
    print(f"{name}: " + ", ".join(out), flush=True)
    del c


import sys as _s
if len(_s.argv) > 3 and _s.argv[3] == "pme":
    variant("A1 pme, DisablePmeStream", None, props={"DisablePmeStream": "true"})
    variant("A2 CutoffPeriodic", None, method=app.CutoffPeriodic)
else:
    variant("A pme + kc(async)", None)
    variant("B + merged(async)", True)
    variant("C + merged(sync)", False)
