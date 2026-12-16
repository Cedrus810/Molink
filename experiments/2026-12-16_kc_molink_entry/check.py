"""attach() 端到端(2026-12-16):molink.forces.attach 把 kernelcraft_region 加进 driver 的 System,CUDA Context 里取
group 1 的能量与力,对 KERNELCRAFT oracle(各算子之和)在同一组 float32 坐标上算的值比较。
判据:能量相对 1e-10(模块内部 fp64);力 max|ΔF| ≤ 1e-6·max|F|(模块输出 float32 力,单个分量的舍入 ≤ 2^-24 ≈ 6e-8 相对,
约 16 倍余量)。另查:Context.setParameter("pull_at") 生效;MOLINKForce.setTableValues 换表生效。
用法:python check.py instance.json"""
import json
import sys

import numpy as np
import openmm as mm
import openmm.unit as u

sys.path.insert(0, "/home/ruigengji/molink/compiler")
sys.path.insert(0, "/home/ruigengji/molink")
import driver  # noqa: E402
from kernelcraft.operators import oracle  # noqa: E402
from kernelcraft.runtime import table_spline as ts  # noqa: E402
from molink.forces import attach  # noqa: E402
from molink.runtime import commit_checks  # noqa: E402
import yaml  # noqa: E402

inst = json.load(open(sys.argv[1]))
m = yaml.safe_load(open("/home/ruigengji/molink/molink/forces/manifests/kernelcraft_region.yaml"))
b = driver.build(m, inst)
idx = attach(b["system"], m, inst)
import molinkforce  # noqa: E402  (attach 已装插件)
f_kc = molinkforce.MOLINKForce.cast(b["system"].getForce(idx[0]))   # getForce 返回基类 Force
ctx = mm.Context(b["system"], b["integrator"], mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
ctx.setPositions(b["positions"] * u.nanometer)
ok = True


def compare(label, ops_params):
    global ok
    st = ctx.getState(getEnergy=True, getForces=True, getPositions=True, groups={1})
    commit_checks.run()
    x = np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer)).astype(np.float32).astype(np.float64)
    e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    f = np.asarray(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
    eo, fo = 0.0, np.zeros_like(x)
    for typ, p in ops_params:
        r = oracle.evaluate(typ, p, x, box=None, base_dir=inst["base_dir"])
        eo += r["energy"]
        fo += r["forces"]
    de, df = abs(e - eo), float(np.abs(f - fo).max())
    good = de <= 1e-10 * max(abs(eo), 1.0) and df <= 1e-6 * max(float(np.abs(fo).max()), 1.0)
    ok &= good
    print(f"{label:>14}: E {e:.12f} oracle {eo:.12f} |dE| {de:.3g}  max|dF| {df:.3g} (max|F| {np.abs(fo).max():.3g})  "
          f"{'PASS' if good else 'FAIL'}", flush=True)


ops = [(o["type"], dict(o["params"])) for o in inst["operators"]]
compare("initial", ops)
ctx.setParameter("pull_at", 1.2)
ops[0][1]["at"] = 1.2
compare("pull_at=1.2", ops)
g = np.linspace(1.5, 3.14, 20)
new = ts.coefficients(2.0 * np.sin(3 * g), [20], [1.5, 3.14], periodic=False)
f_kc.setTableValues(0, np.ascontiguousarray(new))
f_kc.updateParametersInContext(ctx)
np.save("angle_coeffs_new.npy", new)
ops[2][1]["coeff_file"] = "angle_coeffs_new.npy"
compare("table swapped", ops)
ctx.getIntegrator().step(500)
compare("500 steps", ops)
print("check", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
