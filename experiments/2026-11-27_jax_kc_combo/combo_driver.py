"""A0.2 `molink run` 的 MD 侧 driver:water306 + KERNELCRAFT bias(计划 §A1)。

在 water306_driver 的基础上,把 group 2 的 bias 力加进 System(driver 负责,组 2):
  MOLINK_COMBO_MODE = fused | unfused | native | none
    fused/unfused → MOLINKForce("abi.module") + libkernelcraft_module.so,计划路径取 bias.json 的 plans;
    native       → 同 CV 的 OpenMM 原生对照(CustomBondForce / CustomCVForce,都开 PBC,构造同
                   experiments/2026-11-20_md_force_region/openmm_seam.py:118-138);
    none         → 不加(group 2 空,即纯 JAX 臂)。
  MOLINK_COMBO_BIAS     bias.json 路径(make_bias.py 输出;K 决定 CV 集合)
  MOLINK_COMBO_KC_MODULE libkernelcraft_module.so 路径(fused/unfused 必填)
JAX 势由 manifest jax_mlp 的 builder 加进 group 1(instance 的 force_group;System 不含 NonbondedForce,
builder 自动加零参数的那个)。初态、积分器、记录间隔与 water306_driver 相同。
"""
import json
import os

import numpy as np
import openmm as mm
import openmm.unit as u


def native_bias_forces(bias, group=2):
    """bias.json 的 CV 列表 → OpenMM 原生 CustomBondForce / CustomCVForce(组 group,开 PBC)。"""
    import openmm as _mm
    forces = []
    for cv in bias["cv"]:
        g = cv["g"]
        if cv["type"] == "distance":
            b = _mm.CustomBondForce(f"0.5*{g}*(r-{cv['d0']!r})^2")
            b.addGlobalParameter(g, cv["k"])
            b.addBond(cv["i"], cv["j"], [])
            b.setUsesPeriodicBoundaryConditions(True)
            b.setForceGroup(group)
            forces.append(b)
        else:
            inner = _mm.CustomBondForce(f"1/(1+(r/{cv['r0']})^{cv['p']})")
            for p in cv["a"]:
                for q in cv["b"]:
                    if p != q:
                        inner.addBond(p, q, [])
            inner.setUsesPeriodicBoundaryConditions(True)
            cvf = _mm.CustomCVForce(f"0.5*{g}*(C-{cv['c0']!r})^2")
            cvf.addGlobalParameter(g, cv["k"])
            cvf.addCollectiveVariable("C", inner)
            cvf.setForceGroup(group)
            forces.append(cvf)
    return forces


def kernelcraft_bias_force(bias, mode, module, group=2):
    import molinkforce
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(module)
    f.setModuleConfig(json.dumps({"plan_file": bias["plans"][mode]}))
    for g in bias["globals"]:
        f.addGlobalParameter(g["name"], g["default"])
    f.setForceGroup(group)
    return f


def build_bias_forces(bias, mode, module, group=2):
    if mode == "none":
        return []
    if mode in ("fused", "unfused"):
        return [kernelcraft_bias_force(bias, mode, module, group)]
    if mode == "native":
        return native_bias_forces(bias, group)
    raise ValueError(f"MOLINK_COMBO_MODE {mode!r} not one of fused/unfused/native/none")


def build(manifest, instance):
    mode = os.environ.get("MOLINK_COMBO_MODE", "none")
    bias_path = os.environ.get("MOLINK_COMBO_BIAS")
    module = os.environ.get("MOLINK_COMBO_KC_MODULE")
    if mode != "none" and not bias_path:
        raise ValueError("MOLINK_COMBO_BIAS (bias.json) is required unless mode=none")
    bias = json.load(open(bias_path)) if bias_path and mode != "none" else None

    ph = (bias or {}).get("phasea", "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks")
    c = np.load(f"{ph}/cfg.npz")
    o = np.load(f"{ph}/omm.npz")
    sym = [str(s) for s in c["cubic/sym"]]
    s = mm.System()
    for x in sym:
        s.addParticle({"H": 1.008, "O": 15.999}[x])
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in c["cubic/box"]])
    if bias is not None:
        if bias["n_atoms"] != len(sym):
            raise ValueError(f"bias.json n_atoms {bias['n_atoms']} != driver {len(sym)}")
        for f in build_bias_forces(bias, mode, module):
            s.addForce(f)
    return {"system": s, "positions": o["md/pos"], "box": c["cubic/box"],
            "integrator": mm.VerletIntegrator(0.0005 * u.picosecond), "platform": "CUDA",
            "properties": {"Precision": "mixed"}, "temperature": 300.0, "seed": 2026, "report_interval": 100}
