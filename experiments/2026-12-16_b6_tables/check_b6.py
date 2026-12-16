"""B6 生效步(2026-12-16;PLAN P1.2):同步 / 异步执行各一次。每轮先走 37 步,读 group 1 能量 / 力对 oracle(当前两张表);
再做一次 RangeUpdate(ang 只写一段、dist 整表)+ updateParametersInContext,不走步直接再读,应等于 oracle(新表)——
即更新在下一次力评估生效。另查 Force 里 ang 表的值(getTableValues)与方法手里的整表逐位相同(分段写入只改了那一段)。
判据同入口实验 check.py:|dE| ≤ 1e-10·max(|E|, 1),max|dF| ≤ 1e-6·max(max|F|, 1)(float32 位置给 oracle)。
用法:python check_b6.py OUTDIR"""
import json
import os
import sys

import numpy as np
import openmm as mm
import openmm.unit as u

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/home/ruigengji/molink/compiler")
import b6_entry  # noqa: E402
import driver_b6  # noqa: E402
from kernelcraft.lowering import templates as tpl  # noqa: E402
from kernelcraft.operators.oracle.cv import cv_table_bias  # noqa: E402
from molink.forces.entries import kernelcraft_region as kr  # noqa: E402
from molink.runtime import commit_checks  # noqa: E402

out = sys.argv[1]
ok = True
for asy in (False, True):
    inst = json.load(open(os.path.join(HERE, f"instance_range_{'async' if asy else 'sync'}.json")))
    b = driver_b6.build({}, inst)
    (f,) = kr.build(inst, b["system"])
    f.setForceGroup(1)
    b["system"].addForce(f)
    ctx = mm.Context(b["system"], b["integrator"], mm.Platform.getPlatformByName("CUDA"), b["properties"])
    ctx.setPositions(b["positions"] * u.nanometer)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    m = b6_entry.RangeUpdate(f, "range")
    m.start(ctx, out, 0, None, 100)
    axes = [tpl.table_axes(o["params"], HERE) for o in inst["operators"]]

    def cmp(label):
        st = ctx.getState(getEnergy=True, getForces=True, getPositions=True, groups={1})
        commit_checks.run(commit_checks.scopes_of(ctx))
        x = np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer)).astype(np.float32).astype(np.float64)
        e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        fr = np.asarray(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
        ea, fa, _ = cv_table_bias(x, axes[0], 0, [20], m.a, None)
        ed, fd, _ = cv_table_bias(x, axes[1], 0, [30], m.d, None)
        eo, fo = ea + ed, fa + fd
        de, df = abs(e - eo), float(np.abs(fr - fo).max())
        good = de <= 1e-10 * max(abs(eo), 1.0) and df <= 1e-6 * max(float(np.abs(fo).max()), 1.0)
        same = np.array_equal(np.asarray(f.getTableValues(m.ia)), m.a) and np.array_equal(np.asarray(f.getTableValues(m.id)), m.d)
        print(f"{'async' if asy else 'sync '} {label:>16}: E {e:.12f} oracle {eo:.12f} |dE| {de:.3g} max|dF| {df:.3g}"
              f"  host tables equal {same}  {'PASS' if good and same else 'FAIL'}", flush=True)
        return good and same

    step = 0
    for k in range(1, 6):
        b["integrator"].step(37)
        step += 37
        ok &= cmp(f"k{k - 1} step {step}")
        m.boundary(ctx, step)
        ok &= cmp(f"after update k{k}")
    del ctx
print("check_b6", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
