"""cv_table_bias 非周期表进真 OpenMM(ABI 15 模块):MOLINKForce 运行期表 vs OpenMM 原生 Continuous2DFunction(非周期)
+ min(max()) 截断(openmm-ES PathBMetaD 的写法,physics_contract §5 N1)。由 module_check.py 派生(2026-12-15):
轴 1 = 距离 (2963, 2986)(d181phi 首原子到 d181psi 末原子),网格 [d0 − 0.25, d0 + 0.05] nm(第二组检查把它挪到
d0 之下,使距离在网格外、截断生效);轴 2 = d181psi,非周期网格 [−π, π]。37 × 37 节点。
以下为原 module_check.py 的说明(体系、判据、检查点同):

用户 2026-12-15:"我们现在任务就是大开发 往前快速推"。PLAN_2026-12-03 §2 第 2 条"可更新表偏置"。
体系:PTP1B closed(equil_state.xml),2D 表 T(d181phi, d181psi)(cvs.json 第 2、3 行的原子),网格 37 × 37 周期 [−π, π]。
表值 = 若干高斯山丘之和(MetaD 形状),首尾节点相等。四个 force group:
  1 kct  KERNELCRAFT 计划经 MOLINKForce + addTable("bias"):系数从运行期表来(setTableValues + updateParametersInContext)
  2 kcp  同一计划、不加运行期表:用计划里的初值(coeff_file = 表 A),之后不随改表变
  3 omm  OpenMM 原生:CustomCVForce("tab(phi, psi)") + 两个 CustomTorsionForce theta,tab = Continuous2DFunction(周期)
         (改表:setFunctionParameters + updateParametersInContext)
参照 = omm 在 double Context。判据同 M-D 第一段(用户 2026-11-20 同意):|dE| ≤ √3·2⁻²⁴·max|x|·Σ‖F‖,
max|dF| ≤ 2 × |F_omm,mixed − F_omm,double|。
检查点:表 A 初态;改成表 B(kct 跟着变,kcp 仍等于 A);Langevin 200 步后;动力学中每 50 步换一张新表、共 500 步之后。
再量一次提交开销:kct 与 omm 各 20 次"改表 + 1 步 + 取能量"减去"1 步 + 取能量"的中位数。
冒烟级,不可续跑。用法:python module_check.py --out DIR --module SO --molink-build DIR
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

MOLINK = "/home/ruigengji/molink"
sys.path.insert(0, os.path.join(MOLINK, "compiler"))
sys.path.insert(0, os.path.join(MOLINK, "experiments/2026-12-15_kc_full_job"))
SHAPE = [37, 37]


def hills_table(rng, nh, lim):
    """非周期网格 lim = [lo1, hi1, lo2, hi2] 上 nh 个高斯山丘之和,37 × 37 节点(含两端)。"""
    gx = np.linspace(lim[0], lim[1], SHAPE[0])
    gy = np.linspace(lim[2], lim[3], SHAPE[1])
    X, Y = np.meshgrid(gx, gy)
    V = np.zeros_like(X)
    for _ in range(nh):
        c = [rng.uniform(lim[0], lim[1]), rng.uniform(lim[2], lim[3])]
        sx, sy = rng.uniform(0.15, 0.3) * (lim[1] - lim[0]), rng.uniform(0.3, 0.6)
        h = rng.uniform(0.5, 2.0)
        V += h * np.exp(-0.5 * (((X - c[0]) / sx) ** 2 + ((Y - c[1]) / sy) ** 2))
    return V.ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--module", required=True)
    ap.add_argument("--molink-build", required=True)
    ap.add_argument("--case", choices=["inside", "outside"], default="inside")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    a.out = os.path.join(a.out, a.case)
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "module_check.log"), "a")

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    import full_job as fj
    import openmm as mm
    import openmm.unit as u
    from kernelcraft.runtime import force_region
    from kernelcraft.runtime import table_spline as ts
    from molink.runtime import commit_checks
    mf = fj.load_molinkforce(a.molink_build)
    mm_, u_, make_system, state0, rows, ro, s0, box, n, _ = fj.setup(a, log)
    (_, at_phi, *_r1), (_, at_psi, *_r2) = rows[1], rows[2]
    DA = (at_phi[0], at_psi[3])
    pos0 = np.asarray(state0.getPositions(asNumpy=True).value_in_unit(u.nanometer))
    d0 = float(np.linalg.norm(pos0[DA[1]] - pos0[DA[0]]))
    lim = ([d0 - 0.25, d0 + 0.05] if a.case == "inside" else [d0 - 0.4, d0 - 0.1]) + [-math.pi, math.pi]
    log(f"case {a.case}: distance {DA} d0 {d0:.4f} nm, d181psi {at_psi}; grid {SHAPE} non-periodic, limits {lim}")
    rng = np.random.default_rng(20261215)
    tabs = [hills_table(rng, 12, lim) for _ in range(12)]
    coeffs = [ts.coefficients(v, SHAPE, lim, periodic=False) for v in tabs]
    np.save(os.path.join(a.out, "coeff_A.npy"), coeffs[0])

    op = {"name": "metad", "type": "cv_table_bias", "kind": "force_provider",
          "params": {"kind": "distance", "atoms": {"indices": list(DA)}, "lo": lim[0], "hi": lim[1],
                     "kind2": "torsion", "atoms2": {"indices": list(at_psi)}, "lo2": lim[2], "hi2": lim[3],
                     "periodic": 0, "nx": SHAPE[0], "ny": SHAPE[1], "table": "bias", "coeff_file": "coeff_A.npy"},
          "inputs": [{"buffer": "positions", "epoch": "t"}],
          "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}
    spec, _g = fj.kc_spec(rows[:1], s0[:1], n, box)
    spec["operators"] = [op]
    spec["contract"]["operators_declared"] = ["metad"]
    from kernelcraft.lowering import templates as tpl
    axes = tpl.table_axes(op["params"])
    (clo, chi), (clo2, chi2) = axes[0][4:6], axes[1][4:6]
    log(f"clamp limits {clo!r} {chi!r} / {clo2!r} {chi2!r}")
    region = force_region.export(spec, base_dir=a.out, fuse=False)
    plan = os.path.join(a.out, "plan.txt")
    force_region.write_module_plan(region, plan)
    log(f"plan: launches {len(region['launches'])}, tables {region['explain'].get('tables')}")
    ncoef = region["tables"]["bias"]["count"]

    def kc(group, runtime_table):
        f = mf.MOLINKForce("abi.module")
        f.setModuleLibrary(a.module)
        f.setModuleConfig(json.dumps({"plan_file": plan}))
        if runtime_table:
            ti = f.addTable("bias", [ncoef])
            f.setTableValues(ti, np.ascontiguousarray(coeffs[0]))
        f.setForceGroup(group)
        return f

    def omm(group):
        cv = mm.CustomCVForce(f"tab(min(max(d, {clo!r}), {chi!r}), min(max(psi, {clo2!r}), {chi2!r}))")
        b = mm.CustomBondForce("r")
        b.addBond(*DA, [])
        b.setUsesPeriodicBoundaryConditions(True)
        cv.addCollectiveVariable("d", b)
        t = mm.CustomTorsionForce("theta")
        t.addTorsion(*at_psi, [])
        t.setUsesPeriodicBoundaryConditions(True)
        cv.addCollectiveVariable("psi", t)
        cv.addTabulatedFunction("tab", mm.Continuous2DFunction(SHAPE[0], SHAPE[1], list(tabs[0]), *lim, False))
        cv.setForceGroup(group)
        return cv

    f_kct, f_kcp, f_omm = kc(1, True), kc(2, False), omm(3)
    f_ref = omm(3)
    c_mix = fj.make_context(mm, u, make_system, state0, [f_kct, f_kcp, f_omm])
    c_dbl = fj.make_context(mm, u, make_system, state0, [f_ref], "double")
    force_region.register_commit_check(a.module)
    results, ok_all = [], True
    cur = {"kct": 0, "omm": 0}

    def set_table(k):
        f_kct.setTableValues(0, np.ascontiguousarray(coeffs[k]))
        f_kct.updateParametersInContext(c_mix)
        for f, c in ((f_omm, c_mix), (f_ref, c_dbl)):
            f.getTabulatedFunction(0).setFunctionParameters(SHAPE[0], SHAPE[1], list(tabs[k]), *lim)
            f.updateParametersInContext(c)
        cur["kct"] = cur["omm"] = k

    def evaluate(label, kcp_table):
        nonlocal ok_all
        st = c_mix.getState(getPositions=True)
        pp = np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer))
        dd = pp[DA[1]] - pp[DA[0]]
        log(f"{label:>18} distance {float(np.linalg.norm(dd - 8.0 * np.round(dd / 8.0))):.5f} nm (grid {lim[0]:.4f}..{lim[1]:.4f})")
        c_dbl.setPositions(st.getPositions())
        c_dbl.setPeriodicBoxVectors(*st.getPeriodicBoxVectors())
        pos = np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer))
        ref = c_dbl.getState(getEnergy=True, getForces=True, groups={3})  # 只取表那一组(体系自身的力在 group 0)
        e_ref = ref.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        f_ref_ = np.asarray(ref.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
        out = {}
        for g in (1, 2, 3):
            s = c_mix.getState(getEnergy=True, getForces=True, groups={g})
            out[g] = (s.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                      np.asarray(s.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)))
        commit_checks.run()
        noise = 2.0 * float(np.abs(out[3][1] - f_ref_).max())
        ebound = math.sqrt(3) * 2.0 ** -24 * float(np.abs(pos).max()) * float(np.linalg.norm(f_ref_, axis=1).sum())
        for g, nm in ((1, "kct"), (3, "omm")):
            de, df = abs(out[g][0] - e_ref), float(np.abs(out[g][1] - f_ref_).max())
            ok = de <= ebound and (df <= noise or g == 3)
            ok_all &= ok
            results.append({"case": label, "impl": nm, "E": out[g][0], "E_ref": e_ref, "dE": de, "E_bound": ebound,
                            "max_dF": df, "F_noise2": noise, "max_F": float(np.abs(f_ref_).max()), "pass": bool(ok)})
            log(f"{label:>18} {nm}: E {out[g][0]:.10f} (ref {e_ref:.10f})  dE/bound {de / max(ebound, 1e-300):.3g}  "
                f"dF/noise {df / max(noise, 1e-300):.3g}  {'PASS' if ok else 'FAIL'}")
        # kcp:用计划初值(表 kcp_table);直接拿 numpy oracle 比
        from kernelcraft.operators.oracle.cv import cv_table_bias
        bv = np.array(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
        e_o, f_o, _ = cv_table_bias(pos, axes, 0, SHAPE, coeffs[kcp_table], [bv[0][0], bv[1][1], bv[2][2]])
        de, df = abs(out[2][0] - e_o), float(np.abs(out[2][1] - f_o).max())
        # 只用能量判(2026-12-15 改):这一组的用途是确认它停在表 A;上面的力噪声是原生在"当前表"下 mixed − double 之差,
        # 不是表 A 的噪声,oracle 又用 getState 的坐标(模块拿 float 坐标),拿它卡 kcp 的力没有依据。dF 照记。
        ok = de <= ebound
        ok_all &= ok
        results.append({"case": label, "impl": "kcp(plan table %d, vs numpy oracle on float positions)" % kcp_table,
                        "E": out[2][0], "E_ref": e_o, "dE": de, "max_dF": df, "pass": bool(ok)})
        log(f"{label:>18} kcp: E {out[2][0]:.10f} (oracle, table {kcp_table}: {e_o:.10f})  dE/bound "
            f"{de / max(ebound, 1e-300):.3g}  dF/noise {df / max(noise, 1e-300):.3g}  {'PASS' if ok else 'FAIL'}")

    evaluate("table_A", 0)
    set_table(1)
    evaluate("table_B", 0)
    c_mix.getIntegrator().step(200)
    evaluate("200_steps", 0)
    for k in range(10):
        set_table(2 + k % 10)
        c_mix.getIntegrator().step(50)
    evaluate("500_steps_10_tables", 0)

    # 提交开销(冒烟级):改表 + 1 步 + 取能量,减去 1 步 + 取能量
    def timed(fn, reps=20):
        ts_ = []
        for _ in range(reps):
            t = time.perf_counter()
            fn()
            c_mix.getIntegrator().step(1)
            c_mix.getState(getEnergy=True)
            ts_.append(time.perf_counter() - t)
        return float(np.median(ts_)) * 1e3
    base = timed(lambda: None)
    kct = timed(lambda: (f_kct.setTableValues(0, np.ascontiguousarray(coeffs[3])), f_kct.updateParametersInContext(c_mix)))
    om = timed(lambda: (f_omm.getTabulatedFunction(0).setFunctionParameters(
        SHAPE[0], SHAPE[1], list(tabs[3]), *lim), f_omm.updateParametersInContext(c_mix)))
    t0 = time.perf_counter()
    for _ in range(5):
        ts.coefficients(tabs[4], SHAPE, lim, periodic=False)
    fit = (time.perf_counter() - t0) / 5 * 1e3
    log(f"commit cost (median of 20, ms): step+energy {base:.3f}; +kct table commit {kct - base:.3f}; "
        f"+omm setFunctionParameters {om - base:.3f}; host spline fit (numpy) {fit:.1f}")
    json.dump({"ok": bool(ok_all), "results": results, "n_coefficients": ncoef,
               "commit_ms": {"base": base, "kct_extra": kct - base, "omm_extra": om - base, "numpy_fit": fit}},
              open(os.path.join(a.out, "module_check.json"), "w"), indent=1)
    log(f"module_check {'PASS' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
