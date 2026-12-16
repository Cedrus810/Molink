"""两个 Context 同进程交错运行时互不影响(2026-12-16;PLAN_2026-12-03 底座 TODO P1.1;用户:"自己顺着补代码去")。

体系:8 粒子链(experiments/2026-12-16_kc_molink_entry/driver.py,CUDA mixed)。每个 Context 一个 KERNELCRAFT 模块实例:
cv_bias distance(0, 7) harmonic(at 绑全局参数 pull_at)+ cv_table_bias angle(1, 2, 3) 1D 表(运行期表 "angle")。
B 始终正常;A 依次注入三种故障:
  deverr   A 的计划里 cv_bias 发射的 n 改成 5(原子 7 就在体系外;同 2026-12-09 deverr 的失败输入),A 第一次力评估置位守卫标志
  initfail A 的计划绑定了 Force 没声明的全局参数,建 Context 时模块 create 失败
  destroy  A 正常跑几步后销毁(del Context)
每种情形下核对 B:每步之后 B 的 group 1 能量 / 力对 oracle(float32 位置,判据同入口实验 check.py);B 的 setParameter、
setTableValues 照常生效;B 的提交前检查通过。A:deverr 时 A 的力评估报错、A 的提交前检查报错。
修复前(进程级守卫标志)预期 B 在 A deverr 之后也报错——用旧模块先跑一次留作对照。
用法:python two_contexts.py OUTDIR MODULE_SO
"""
import copy
import json
import os
import sys

import numpy as np
import openmm as mm
import openmm.unit as u

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/home/ruigengji/molink/compiler")
sys.path.insert(0, "/home/ruigengji/molink/experiments/2026-12-16_kc_molink_entry")
import driver  # noqa: E402
from kernelcraft.operators.oracle.cv import cv_table_bias  # noqa: E402
from kernelcraft.operators import oracle  # noqa: E402
from kernelcraft.runtime import table_spline as ts  # noqa: E402
from molink.forces.entries import kernelcraft_region as kr  # noqa: E402
from molink.runtime import commit_checks  # noqa: E402

out, MOD = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
LOG = open(os.path.join(out, "two_contexts.log"), "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    print(s, file=LOG, flush=True)


g = np.linspace(1.5, 3.14, 20)
C0 = ts.coefficients(-3.0 * np.exp(-0.5 * ((g - 2.6) / 0.2) ** 2), [20], [1.5, 3.14], periodic=False)
C1 = ts.coefficients(2.0 * np.sin(3 * g), [20], [1.5, 3.14], periodic=False)
np.save(os.path.join(out, "c0.npy"), C0)


def inst(tag_dir):
    return {"base_dir": tag_dir, "module": MOD, "force_group": 1, "fuse": False, "globals_map": {"pull.at": "pull_at"},
            "operators": [
                {"name": "pull", "type": "cv_bias",
                 "params": {"kind": "distance", "atoms": {"indices": [0, 7]}, "func": "harmonic", "k": 500.0, "at": 1.5}},
                {"name": "tab", "type": "cv_table_bias",
                 "params": {"kind": "angle", "atoms": {"indices": [1, 2, 3]}, "lo": 1.5, "hi": 3.14, "periodic": 0,
                            "nx": 20, "table": "angle", "coeff_file": "../c0.npy"}}]}


def scopes(ctx):
    f = getattr(commit_checks, "scopes_of", None)
    return f(ctx) if f else None


def run_checks(ctx):
    try:
        commit_checks.run(scopes(ctx)) if getattr(commit_checks, "scopes_of", None) else commit_checks.run()
        return "ok"
    except Exception as e:  # noqa: BLE001
        return f"RAISED {str(e)[:90]}"


def make(name, corrupt=None):
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    b = driver.build({}, {})
    system = b["system"]
    ins = inst(d)
    if corrupt is None:
        (f,) = kr.build(ins, system)
    else:  # 手工建计划再改坏(build 走同样的接线:MOLINKForce + 全局参数 + 表 + 提交前检查)
        region, plan, _ = kr.export_region(ins, system)
        corrupt(region)
        from kernelcraft.runtime import force_region
        force_region.write_module_plan(region, plan)
        from molink.jaxmlp.force import _load_plugins
        _load_plugins()
        import molinkforce
        f = molinkforce.MOLINKForce("abi.module")
        f.setModuleLibrary(MOD)
        tag = f"bad-{name}"
        f.setModuleConfig(json.dumps({"plan_file": plan, "tag": tag}))
        for gname in ("pull_at",):
            f.addGlobalParameter(gname, 1.5)
        f.addTable("angle", [C0.size])
        f.setTableValues(0, C0)
        try:
            force_region.register_commit_check(MOD, tag=tag)
        except TypeError:
            force_region.register_commit_check(MOD)
    f.setForceGroup(1)
    system.addForce(f)
    ctx = mm.Context(system, b["integrator"], mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPositions(b["positions"] * u.nanometer)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    return ctx, f, ins


def check_b(ctx, ins, coeffs, at, label):
    st = ctx.getState(getEnergy=True, getForces=True, getPositions=True, groups={1})
    x = np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer)).astype(np.float32).astype(np.float64)
    e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    f = np.asarray(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
    p0 = dict(ins["operators"][0]["params"], at=at)
    r = oracle.evaluate("cv_bias", p0, x, box=None, base_dir=ins["base_dir"])
    from kernelcraft.lowering import templates as tpl
    p1 = ins["operators"][1]["params"]
    e1, f1, _ = cv_table_bias(x, tpl.table_axes(p1, ins["base_dir"]), 0, [20], coeffs, None)
    eo, fo = r["energy"] + e1, r["forces"] + f1
    de, df = abs(e - eo), float(np.abs(f - fo).max())
    good = de <= 1e-10 * max(abs(eo), 1.0) and df <= 1e-6 * max(float(np.abs(fo).max()), 1.0)
    log(f"  B {label}: E {e:.12f} oracle {eo:.12f} |dE| {de:.3g} max|dF| {df:.3g}  {'PASS' if good else 'FAIL'};"
        f" B checks: {run_checks(ctx)}")
    return good


def corrupt_index(region):
    L = next(L for L in region["launches"] if L["op_name"] == "cv_bias")
    log(f"  corrupting A launch {L['op_name']} ints {L['ints'][:4]}: n 8 -> 5 (atom 7 is then outside)")
    L["ints"][0] = 5


def corrupt_global(region):
    region["globals"] = ["pull_at", "undeclared_param"]


ok = True
results = {}
for case in ("deverr", "initfail", "destroy"):
    log(f"== case {case}")
    try:
        ctxB, fB, insB = make(f"B_{case}")
    except Exception as e:  # noqa: BLE001 - 修复前:上一个 case 的 A 留下的进程级标志让新建的 B 直接失败
        log(f"  B context creation raised: {str(e)[:120]}")
        results[case] = False
        ok = False
        continue
    coeffs, at = C0, 1.5
    ok_case = check_b(ctxB, insB, coeffs, at, "before A")
    ctxA = None
    try:
        if case == "deverr":
            ctxA, fA, _ = make(f"A_{case}", corrupt_index)
        elif case == "initfail":
            ctxA, fA, _ = make(f"A_{case}", corrupt_global)
        else:
            ctxA, fA, _ = make(f"A_{case}")
        log("  A context created")
    except Exception as e:  # noqa: BLE001
        log(f"  A context creation raised: {str(e)[:120]}")
    for k in range(3):
        if ctxA is not None:
            try:
                ctxA.getIntegrator().step(10)
                ctxA.getState(getEnergy=True)
                log(f"  A step block {k}: ok; A checks: {run_checks(ctxA)}")
            except Exception as e:  # noqa: BLE001
                log(f"  A step block {k}: raised {str(e)[:100]}; A checks: {run_checks(ctxA)}")
        try:
            ctxB.getIntegrator().step(10)
            if k == 1:
                at = 1.8
                ctxB.setParameter("pull_at", at)
                coeffs = C1
                fB.setTableValues(0, np.ascontiguousarray(C1))
                fB.updateParametersInContext(ctxB)
            ok_case &= check_b(ctxB, insB, coeffs, at, f"block {k}")
        except Exception as e:  # noqa: BLE001
            ok_case = False
            log(f"  B block {k}: raised {str(e)[:120]}")
        if case == "destroy" and k == 0 and ctxA is not None:
            del ctxA
            ctxA = None
            log("  A destroyed")
    results[case] = bool(ok_case)
    ok &= ok_case
    del ctxB
    ctxA = None
json.dump({"ok": bool(ok), "cases": results}, open(os.path.join(out, "two_contexts.json"), "w"), indent=1)
log("two_contexts", "PASS" if ok else "FAIL", results)
sys.exit(0 if ok else 1)
