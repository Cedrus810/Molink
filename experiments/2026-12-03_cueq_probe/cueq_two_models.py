"""同一 OpenMM 进程加载两个不同的 cueq 模型(openmm_dev,不 import jax)。
model_a、model_b 是同一模型、不同 C2(plan 参数不同),导出时 handle 都是 [0, 1]。
  order = "ab":先 A(应成功)-> 再 B(预期 create 报 handle mismatch,回放得 2/3)-> 再用 A 的 Context 算一次(应不受影响,
                  与 B 之前逐位相同),并在同一进程再新建一个 A 的 Context(去重,应成功)。
  order = "b":新进程只加载 B(应成功;同一物理模型,能量应与 A 在 2 倍噪声内,这里只打印)。
用法:cueq_two_models.py <model_a> <model_b> <libmolink_jax_mlp.so> <order> <out.json>
"""
import json
import sys

import numpy as np
import openmm as mm
import openmm.unit as u

from molink.jaxmlp.force import JaxForce, ensure_neighbor_source

MA, MB, LIB, ORDER, OUT = sys.argv[1:6]
c = np.load("/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
sym = [str(x) for x in c["cubic/sym"]]
box = c["cubic/box"]
cuda = mm.Platform.getPlatformByName("CUDA")
KJ, KJNM = u.kilojoule_per_mole, u.kilojoule_per_mole / u.nanometer


def context(mdir):
    s = mm.System()
    for x in sym:
        s.addParticle({"H": 1.008, "O": 15.999}[x])
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ensure_neighbor_source(s, 0.5, periodic=True)
    s.addForce(JaxForce(mdir, module=LIB, force_group=1))
    ctx = mm.Context(s, mm.VerletIntegrator(0.0005), cuda, {"Precision": "mixed"})
    ctx.setPositions(c["cubic/pos"])
    return ctx


def ef(ctx):
    st = ctx.getState(getEnergy=True, getForces=True, groups={1})
    return st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM))


r = {"order": ORDER}
if ORDER == "ab":
    ca = context(MA)
    e0, f0 = ef(ca)
    r["A_energy"] = e0
    try:
        cb = context(MB)
        r["B_error"] = None
        r["B_energy"] = ef(cb)[0]
    except Exception as e:
        r["B_error"] = str(e)
    e1, f1 = ef(ca)
    r["A_after_energy"] = e1
    r["A_after_max_dF"] = float(np.abs(f1 - f0).max())
    ca2 = context(MA)
    r["A_new_context_energy"] = ef(ca2)[0]
    r["pass"] = (r["B_error"] is not None and "cueq handle mismatch" in r["B_error"]
                 and "exported 0, replayed 2" in r["B_error"] and e1 == e0 and r["A_new_context_energy"] == e0)
else:
    cb = context(MB)
    r["B_energy"] = ef(cb)[0]
    r["pass"] = np.isfinite(r["B_energy"])
r["jax_imported"] = "jax" in sys.modules
r["pass"] = bool(r["pass"]) and not r["jax_imported"]
json.dump(r, open(OUT, "w"), indent=1)
print(json.dumps(r, indent=1), flush=True)
