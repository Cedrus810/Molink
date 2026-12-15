"""com_distance(组心距离,ABI 15,2026-12-16;用户:"继续做就行了")进真 OpenMM vs 原生 CustomCentroidBondForce。

体系 PTP1B closed(equil_state.xml)。组 A = 原子 2960–2979 的重原子,组 B = 3100–3139 的重原子。一个 KERNELCRAFT 计划里两项
(force group 1),原生同义两项(group 3):
  a. cv_bias com_distance,质量加权(weights_file = 质量),harmonic κ = 500,at = d0 + 0.1(全局参数 ka / ata);
     原生 CustomCentroidBondForce(2, "0.5*ka*(distance(g1,g2)-ata)^2"),组权重缺省 = 质量
  b. cv_table_bias com_distance,等权,1D 自然样条表 [dE0 − 0.5, dE0 + 0.5] nm、40 节点;
     原生 CustomCentroidBondForce(组权重全 1)+ Continuous1DFunction,自变量 min(max(d, clo), chi)
OpenMM 的组中心不做 PBC 补全,KERNELCRAFT 按组内次序链式补全;初态里蛋白完整、组内相邻原子相距远小于半盒长,两者应一致。
参照 = 原生在 double Context;判据同 M-D 第一段(用户 2026-11-20 同意)。检查点:初态;改 ata 后;Langevin 300 步后。
冒烟级,不可续跑。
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--module", required=True)
    ap.add_argument("--molink-build", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "module_check_com.log"), "a")

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    import full_job as fj
    import openmm as mm
    import openmm.unit as u
    from kernelcraft.operators.oracle.cv import _axis_value
    from kernelcraft.runtime import force_region
    from molink.runtime import commit_checks
    mf = fj.load_molinkforce(a.molink_build)
    _mm, _u, make_system, state0, rows, _ro, s0, box, n, _ = fj.setup(a, log)
    sys0 = make_system()
    heavy = lambda lo_, hi_: [i for i in range(lo_, hi_) if sys0.getParticleMass(i).value_in_unit(u.dalton) > 2.0]
    pos0 = np.asarray(state0.getPositions(asNumpy=True).value_in_unit(u.nanometer))
    from kernelcraft.lowering import templates as tpl
    from kernelcraft.runtime import table_spline as ts
    bx8 = [8.0, 8.0, 8.0]
    GA, GB = heavy(2960, 2980), heavy(3100, 3140)
    mass = np.asarray([sys0.getParticleMass(i).value_in_unit(u.dalton) for i in GA + GB])
    np.save(os.path.join(a.out, "w_mass.npy"), mass)
    ax = lambda w: ("com_distance", GA, 0, 1, 0, 1, {"group_b": GB, "weights": w})  # noqa: E731
    d0 = float(_axis_value(pos0, "com_distance", GA, bx8, {"group_b": GB, "weights": mass}))
    de0 = float(_axis_value(pos0, "com_distance", GA, bx8, {"group_b": GB, "weights": None}))
    log(f"groups {len(GA)} + {len(GB)} heavy atoms; d_mass0 {d0:.5f} nm, d_equal0 {de0:.5f} nm")
    G = {"ka": 500.0, "ata": d0 + 0.1}
    LO, HI, NX = de0 - 0.5, de0 + 0.5, 40
    gx = np.linspace(LO, HI, NX)
    vals = 3.0 * np.sin(4.0 * (gx - LO)) + 2.0 * (gx - de0) ** 2
    coeff = ts.coefficients(vals, [NX], [LO, HI], periodic=False)
    np.save(os.path.join(a.out, "com_coeffs.npy"), coeff)
    def io():
        return [{"buffer": "positions", "epoch": "t"}], [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]
    ops = [{"name": "a", "type": "cv_bias", "kind": "force_provider",
            "params": {"kind": "com_distance", "atoms": {"indices": GA}, "atoms_b": {"indices": GB},
                       "weights_file": "w_mass.npy", "func": "harmonic", "k": G["ka"], "at": G["ata"]},
            "inputs": io()[0], "outputs": io()[1]},
           {"name": "b", "type": "cv_table_bias", "kind": "force_provider",
            "params": {"kind": "com_distance", "atoms": {"indices": GA}, "atoms_b": {"indices": GB}, "lo": LO, "hi": HI,
                       "periodic": 0, "nx": NX, "table": "com", "coeff_file": "com_coeffs.npy"},
            "inputs": io()[0], "outputs": io()[1]}]
    (_k, _a, _l, _h, CLO, CHI, _e), = tpl.table_axes(ops[1]["params"], a.out)
    spec, _g = fj.kc_spec(rows[:1], s0[:1], n, box)
    spec["operators"], spec["contract"]["operators_declared"] = ops, [o["name"] for o in ops]
    gmap = {"a.k": "ka", "a.at": "ata"}
    region = force_region.export(spec, base_dir=a.out, fuse=False, globals_map=gmap)
    plan = os.path.join(a.out, "plan_com.txt")
    force_region.write_module_plan(region, plan)
    f_kc = mf.MOLINKForce("abi.module")
    f_kc.setModuleLibrary(a.module)
    f_kc.setModuleConfig(json.dumps({"plan_file": plan}))
    for g in region["globals"]:
        f_kc.addGlobalParameter(g, G[g])
    f_kc.setForceGroup(1)
    force_region.register_commit_check(a.module)

    def native(group):
        fa = mm.CustomCentroidBondForce(2, "0.5*ka*(distance(g1,g2)-ata)^2")
        fa.addGlobalParameter("ka", G["ka"])
        fa.addGlobalParameter("ata", G["ata"])
        fa.addGroup(GA)
        fa.addGroup(GB)
        fa.addBond([0, 1], [])
        fb = mm.CustomCentroidBondForce(2, f"tab(min(max(distance(g1,g2), {CLO!r}), {CHI!r}))")
        fb.addTabulatedFunction("tab", mm.Continuous1DFunction(list(vals), LO, HI))
        fb.addGroup(GA, [1.0] * len(GA))
        fb.addGroup(GB, [1.0] * len(GB))
        fb.addBond([0, 1], [])
        for f_ in (fa, fb):
            f_.setUsesPeriodicBoundaryConditions(True)
            f_.setForceGroup(group)
        return [fa, fb]

    c_mix = fj.make_context(mm, u, make_system, state0, [f_kc] + native(3))
    c_dbl = fj.make_context(mm, u, make_system, state0, native(3), "double")
    ok_all, results = True, []

    def evaluate(label):
        nonlocal ok_all
        st = c_mix.getState(getPositions=True)
        c_dbl.setPositions(st.getPositions())
        pos = np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer))
        ref_ = c_dbl.getState(getEnergy=True, getForces=True, groups={3})
        e_ref = ref_.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        f_ref = np.asarray(ref_.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
        out = {}
        for g in (1, 3):
            s = c_mix.getState(getEnergy=True, getForces=True, groups={g})
            out[g] = (s.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                      np.asarray(s.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)))
        commit_checks.run()
        noise = 2.0 * float(np.abs(out[3][1] - f_ref).max())
        ebound = math.sqrt(3) * 2.0 ** -24 * float(np.abs(pos).max()) * float(np.linalg.norm(f_ref, axis=1).sum())
        dm = float(_axis_value(pos, "com_distance", GA, bx8, {"group_b": GB, "weights": mass}))
        dq = float(_axis_value(pos, "com_distance", GA, bx8, {"group_b": GB, "weights": None}))
        log(f"{label:>12} d_mass {dm:.5f} (at {G['ata']:.5f}), d_equal {dq:.5f} (grid [{LO:.4f}, {HI:.4f}])")
        for g, nm in ((1, "kc"), (3, "omm")):
            de, df = abs(out[g][0] - e_ref), float(np.abs(out[g][1] - f_ref).max())
            ok = de <= ebound and (df <= noise or g == 3)
            ok_all &= ok
            results.append({"case": label, "impl": nm, "E": out[g][0], "E_ref": e_ref, "dE": de, "E_bound": ebound,
                            "max_dF": df, "F_noise2": noise, "pass": bool(ok)})
            log(f"{label:>12} {nm}: E {out[g][0]:.10f} (ref {e_ref:.10f})  dE/bound {de / max(ebound, 1e-300):.3g}  "
                f"dF/noise {df / max(noise, 1e-300):.3g}  {'PASS' if ok else 'FAIL'}")

    evaluate("initial")
    G["ata"] = d0 - 0.15
    for c in (c_mix, c_dbl):
        c.setParameter("ata", G["ata"])
    evaluate("at_changed")
    c_mix.getIntegrator().step(300)
    evaluate("300_steps")
    json.dump({"ok": bool(ok_all), "results": results}, open(os.path.join(a.out, "module_check_com.json"), "w"),
              indent=1)
    log(f"module_check_com {'PASS' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
