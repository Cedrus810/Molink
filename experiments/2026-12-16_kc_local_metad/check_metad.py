"""本地 MetaD 的表在 GPU 上是否等于宿主网格(2026-12-16):attach(含 metad)→ 取走本地方法 → start →
每 100 步 boundary(沉积 + 换表)。在第 1、5、20 次沉积之后,拿 GPU 的 group 1 能量 / 力对 oracle
cv_table_bias(系数 = 方法当前的 coeffs,即宿主网格 V 的样条)。位置先转成 float32 再给 oracle(GPU 用 float32 位置)。
判据同 experiments/2026-12-16_kc_molink_entry/check.py:|dE| ≤ 1e-10·max(|E|, 1),max|dF| ≤ 1e-6·max(max|F|, 1)。
另查:HILLS 行数 = 沉积次数,well-tempered 高度单调不增的趋势不作判据(只记录)。"""
import json
import sys

import numpy as np
import openmm as mm
import openmm.unit as u

sys.path.insert(0, "/home/ruigengji/molink/compiler")
import driver  # noqa: E402
import yaml  # noqa: E402
from kernelcraft.operators.oracle.cv import cv_table_bias  # noqa: E402
from molink.forces import attach  # noqa: E402
from molink.runtime import commit_checks, local_methods  # noqa: E402

inst = json.load(open(sys.argv[1]))
out = sys.argv[2]
m = yaml.safe_load(open("/home/ruigengji/molink/molink/forces/manifests/kernelcraft_region.yaml"))
b = driver.build(m, inst)
attach(b["system"], m, inst)
(md,) = local_methods.take()
ctx = mm.Context(b["system"], b["integrator"], mm.Platform.getPlatformByName("CUDA"), b["properties"])
ctx.setPositions(b["positions"] * u.nanometer)
ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
md.start(ctx, out, 0, None, 100)
ok, step = True, 0
for k in range(1, 21):
    b["integrator"].step(100)
    step += 100
    md.boundary(ctx, step)
    if k not in (1, 5, 20):
        continue
    st = ctx.getState(getEnergy=True, getForces=True, getPositions=True, groups={1})
    commit_checks.run()
    x = np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer)).astype(np.float32).astype(np.float64)
    e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    f = np.asarray(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
    eo, fo, s1 = cv_table_bias(x, md.axes, int(md.periodic), md.shape, md.coeffs, None)
    de, df = abs(e - eo), float(np.abs(f - fo).max())
    good = de <= 1e-10 * max(abs(eo), 1.0) and df <= 1e-6 * max(float(np.abs(fo).max()), 1.0)
    ok &= good
    print(f"hills {md.n:>3} step {step}: s {md.cv(ctx)}  E {e:.12f} oracle {eo:.12f} |dE| {de:.3g}  max|dF| {df:.3g} "
          f"(max|F| {np.abs(fo).max():.3g})  max V {md.V.max():.4f}  {'PASS' if good else 'FAIL'}", flush=True)
rows = open(f"{out}/metad_fes.csv").read().splitlines()
ok &= len(rows) - 1 == md.n == 20
print("hills rows", len(rows) - 1, "heights", [round(float(r.split(",")[-1]), 4) for r in rows[1:]])
print("check_metad", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
