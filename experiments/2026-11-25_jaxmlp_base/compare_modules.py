"""任务 1 第 8 步(docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md):180 上真 OpenMM 对比。

1. DPA4:旧模块 libmolink_jax_dpa4.so + 旧导出 old_* 对 新模块 libmolink_jax_mlp.so + 新导出 new_*,
   water2(edge_in / edge_out)、cubic(cubic / md),mixed;group 1 的能量、力要求逐位相同
   (同一 HLO、同一卡、同一插件,执行是确定的;11-19 单点重复计算之差为 0)。
2. 负对照:new_cubic 的 meta 把 arch 改成 sm_120 -> create 报错且含 "recompile"。
3. 基本形式 + 全局参数:spring_model(E = ½·k·|x0 − x1|²,k 为全局参数)对 HarmonicBondForce(r0 = 0,同一 k);
   setParameter("k", 2k) 后再比(HarmonicBondForce 同步改 k)。判据:能量相对 1e-6、力相对 1e-5(float32 坐标 / 力)。
4. shim 提示:由 run_180.sh 不带 LD_PRELOAD 再跑一次 "dpa4" 子集,检查 stderr 有 "shim not active" 且结果与带 shim 时相同。
用法:compare_modules.py <exp_dir> <old_module.so> <new_module.so> [dpa4|all] > 输出;结果另存 results_<tag>.npz。
"""
import json
import os
import shutil
import sys

import numpy as np
import openmm as mm
import openmm.unit as u

mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])  # MOLINKForce 的 CUDA kernel(同 test_jax_dpa4_openmm.py)
import molinkforce  # noqa: E402

HERE, OLD_LIB, NEW_LIB = sys.argv[1], sys.argv[2], sys.argv[3]
WHAT = sys.argv[4] if len(sys.argv) > 4 else "all"
TAG = os.environ.get("RESULT_TAG", "shim")
PLUGIN = os.environ["MOLINK_PJRT_PLUGIN"]
PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
KJ, KJNM = u.kilojoule_per_mole, u.kilojoule_per_mole / u.nanometer
cuda = mm.Platform.getPlatformByName("CUDA")
failures = 0


def check(ok, what):
    global failures
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}", flush=True)
    failures += 0 if ok else 1


def build(sym, box, model_dir, lib):
    meta = json.load(open(os.path.join(model_dir, "meta.json")))
    s = mm.System()
    for x in sym:
        s.addParticle({"H": 1.008, "O": 15.999}.get(x, 12.0))
    if box is not None:
        s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    nb = mm.NonbondedForce()  # 只为让 OpenMM 建邻居表;参数全 0
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic if box is not None else mm.NonbondedForce.CutoffNonPeriodic)
    nb.setCutoffDistance(0.6)
    for _ in sym:
        nb.addParticle(0.0, 0.1, 0.0)
    s.addForce(nb)
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(lib)
    f.setModuleConfig(json.dumps({"plugin": PLUGIN, "executable": os.path.join(model_dir, "model.pjrt"),
                                  "meta": os.path.join(model_dir, "meta.json")}))
    f.addNeighborList("dpa4", list(range(len(sym))), [], meta["rcut_nm"])
    f.setForceGroup(1)
    s.addForce(f)
    return s


def group1(ctx):
    st = ctx.getState(getEnergy=True, getForces=True, groups={1})
    return st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM))


def cases():
    c = np.load(os.path.join(PHASEA, "cfg.npz"))
    o = np.load(os.path.join(PHASEA, "omm.npz"))

    def case(t):
        return [str(x) for x in c[f"{t}/sym"]], c[f"{t}/pos"], (c[f"{t}/box"] if bool(c[f"{t}/periodic"]) else None)

    out = {t: case(t) for t in ("edge_in", "edge_out", "cubic")}
    sym, _, box = out["cubic"]
    out["md"] = (sym, o["md/pos"], box)
    return out


saved = {}
# 判据(第一版"逐位相同"不成立:同一模块、同一 .pjrt 换个 Context 结果就差末位,run_180 第 2、3 次运行旧模块 edge_in 能量差 4.2e-5;
# 同一 MLIR 编两次 .pjrt 也不逐字相同)。改为与噪声比:旧模块 + 旧导出建 3 个 Context,两两之差的最大值为噪声 N;
# 新模块 + 新导出、新模块 + 旧 .pjrt(交叉)与旧的每一次之差的最大值 ≤ 2·N(能量、力各自判)。2 倍是 Claude 定的余量。
REPS = 3
print(f"[dpa4] old module + old export (x{REPS}, noise) vs new module + new export and new module + old .pjrt (mixed, group 1)",
      flush=True)
model_of = {"edge_in": "water2", "edge_out": "water2", "cubic": "cubic", "md": "cubic"}


def run(sym, pos, box, mdir, lib):
    ctx = mm.Context(build(sym, box, mdir, lib), mm.VerletIntegrator(0.0005), cuda, {"Precision": "mixed"})
    ctx.setPositions(pos)
    r = group1(ctx)
    del ctx
    return r


def spread(a, b):
    return abs(a[0] - b[0]), float(np.abs(a[1] - b[1]).max())


for tag, (sym, pos, box) in cases().items():
    mdl = model_of[tag]
    cross = os.path.join(HERE, "cross_" + mdl)
    if not os.path.isdir(cross):
        os.makedirs(cross)
        shutil.copy(os.path.join(HERE, "new_" + mdl, "meta.json"), cross)
        os.symlink(os.path.join(HERE, "old_" + mdl, "model.pjrt"), os.path.join(cross, "model.pjrt"))
    olds = [run(sym, pos, box, os.path.join(HERE, "old_" + mdl), OLD_LIB) for _ in range(REPS)]
    new = run(sym, pos, box, os.path.join(HERE, "new_" + mdl), NEW_LIB)
    crs = run(sym, pos, box, cross, NEW_LIB)
    pairs = [spread(olds[a], olds[b]) for a in range(REPS) for b in range(a + 1, REPS)]
    ne, nf = max(p[0] for p in pairs), max(p[1] for p in pairs)
    saved[f"{tag}/E"], saved[f"{tag}/F"] = new[0], new[1]
    saved[f"{tag}/noiseE"], saved[f"{tag}/noiseF"] = ne, nf
    for label, x in (("new module + new export", new), ("new module + old .pjrt", crs)):
        de = max(spread(x, o)[0] for o in olds)
        df = max(spread(x, o)[1] for o in olds)
        print(f"  {tag:8s} {label}: max |dE| vs old {de:.3g} (noise {ne:.3g}), max |dF| {df:.3g} (noise {nf:.3g}); "
              f"|E| {abs(olds[0][0]):.6g}", flush=True)
        check(de <= 2 * ne and df <= 2 * nf if ne > 0 and nf > 0 else de == 0 and df == 0,
              f"{tag}: {label} within 2x the old module's run-to-run noise")
np.savez(os.path.join(HERE, f"results_{TAG}.npz"), **saved)

if WHAT == "all":
    print("[arch] meta arch sm_120 on this GPU -> create error", flush=True)
    bad = os.path.join(HERE, "bad_arch")
    shutil.rmtree(bad, ignore_errors=True)
    os.makedirs(bad)
    meta = json.load(open(os.path.join(HERE, "new_cubic", "meta.json")))
    meta["arch"] = "sm_120"
    json.dump(meta, open(os.path.join(bad, "meta.json"), "w"))
    os.symlink(os.path.join(HERE, "new_cubic", "model.pjrt"), os.path.join(bad, "model.pjrt"))
    sym, pos, box = cases()["cubic"]
    try:
        mm.Context(build(sym, box, bad, NEW_LIB), mm.VerletIntegrator(0.0005), cuda, {"Precision": "mixed"})
        check(False, "arch mismatch rejected")
    except Exception as e:  # noqa: BLE001
        print(f"  error: {str(e)[:300]}", flush=True)
        check("recompile" in str(e) and "sm_120" in str(e), "arch mismatch rejected with the recorded arch and 'recompile'")

    print("[positions + globals] spring (k global) vs HarmonicBondForce(r0 = 0)", flush=True)
    sdir = os.path.join(HERE, "spring")
    meta = json.load(open(os.path.join(sdir, "meta.json")))
    k0 = meta["globals_default"][0]
    s = mm.System()
    s.addParticle(1.0)
    s.addParticle(1.0)
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(NEW_LIB)
    f.setModuleConfig(json.dumps({"plugin": PLUGIN, "executable": os.path.join(sdir, "model.pjrt"),
                                  "meta": os.path.join(sdir, "meta.json")}))
    f.addGlobalParameter("k", k0)
    f.setForceGroup(1)
    s.addForce(f)
    hb = mm.HarmonicBondForce()
    hb.addBond(0, 1, 0.0, k0)
    hb.setForceGroup(2)
    s.addForce(hb)
    ctx = mm.Context(s, mm.VerletIntegrator(0.0005), cuda, {"Precision": "mixed"})
    ctx.setPositions([mm.Vec3(0.1, 0.2, 0.3), mm.Vec3(0.45, 0.1, 0.25)])
    for k in (k0, 2.0 * k0):
        ctx.setParameter("k", k)
        hb.setBondParameters(0, 0, 1, 0.0, k)
        hb.updateParametersInContext(ctx)
        sj = ctx.getState(getEnergy=True, getForces=True, groups={1})
        sh = ctx.getState(getEnergy=True, getForces=True, groups={2})
        ej, eh = sj.getPotentialEnergy().value_in_unit(KJ), sh.getPotentialEnergy().value_in_unit(KJ)
        fj = np.asarray(sj.getForces(asNumpy=True).value_in_unit(KJNM))
        fh = np.asarray(sh.getForces(asNumpy=True).value_in_unit(KJNM))
        print(f"  k {k}: E jax {ej:.10g} harmonic {eh:.10g}; max|dF| {np.abs(fj - fh).max():.3g} (max|F| {np.abs(fh).max():.3g})",
              flush=True)
        check(abs(ej - eh) <= 1e-6 * abs(eh) and np.abs(fj - fh).max() <= 1e-5 * np.abs(fh).max(),
              f"k = {k}: positions-form module with a global parameter matches HarmonicBondForce")
    del ctx

print(f"failures: {failures}", flush=True)
sys.exit(1 if failures else 0)
