"""cv_bias 进真 OpenMM(ABI 15 模块,2026-12-16;用户:"继续做就行了")vs 原生自定义力。

体系 PTP1B closed(equil_state.xml)。一个 KERNELCRAFT 计划里三项(force group 1),原生三项同义(group 3):
  a. 角度 (2974, 2976, 2978) upper_wall:κ = 200,at = θ0 − 0.1(墙起作用),exp 4,eps 0.5,offset 0.02;
     原生 CustomAngleForce "k*step(u)*u^4; u=(theta-at+off)/eps"
  b. 配位数 组 A = 2960–2979、组 B = 2980–3019 的重原子,r0 0.45 nm,p 6,lower_wall:κ = 5,at = C0 + 2,exp 2,eps 1;
     原生 CustomCVForce "k*step(u)*u^2; u=-(c-at-off)/eps",c = CustomBondForce 对所有原子对求 r0^p/(r0^p + r^p)
  c. 二面角 d181psi harmonic:κ = 30,at = 3.1(差值折回);原生 CustomTorsionForce(周期折回)
κ、at 都是全局参数(名字两边相同),中途把 a、c 的 at 各改一次。参照 = 原生在 double Context;判据同 M-D 第一段
(用户 2026-11-20 同意)。检查点:初态;改 at 后;Langevin 300 步后。冒烟级,不可续跑。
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
    logf = open(os.path.join(a.out, "module_check_bias.log"), "a")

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
    bx8 = [8.0, 8.0, 8.0]
    ANG = [2974, 2976, 2978]
    PSI = list(rows[2][1])
    GA, GB, R0, PP = heavy(2960, 2980), heavy(2980, 3020), 0.45, 6
    th0 = float(_axis_value(pos0, "angle", ANG, bx8))
    c0 = float(_axis_value(pos0, "coordination", GA, bx8, {"group_b": GB, "r0": R0, "p": PP}))
    log(f"theta0 {th0:.5f} rad, C0 {c0:.4f}")
    G = {"ka": 200.0, "ata": th0 - 0.1, "kc": 5.0, "atc": c0 + 2.0, "kt": 30.0, "att": 3.1}

    def op(name, kind, func, kn, atn, **extra):
        return {"name": name, "type": "cv_bias", "kind": "force_provider",
                "params": {"kind": kind, "func": func, "k": G[kn], "at": G[atn], **extra},
                "inputs": [{"buffer": "positions", "epoch": "t"}],
                "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}

    ops = [op("a", "angle", "upper_wall", "ka", "ata", atoms={"indices": ANG}, exp=4, eps=0.5, offset=0.02),
           op("b", "coordination", "lower_wall", "kc", "atc", atoms={"indices": GA}, atoms_b={"indices": GB}, r0=R0,
              p=PP, exp=2, eps=1.0),
           op("c", "torsion", "harmonic", "kt", "att", atoms={"indices": PSI})]
    spec, _g = fj.kc_spec(rows[:1], s0[:1], n, box)
    spec["operators"], spec["contract"]["operators_declared"] = ops, [o["name"] for o in ops]
    gmap = {"a.k": "ka", "a.at": "ata", "b.k": "kc", "b.at": "atc", "c.k": "kt", "c.at": "att"}
    region = force_region.export(spec, fuse=False, globals_map=gmap)
    plan = os.path.join(a.out, "plan_bias.txt")
    force_region.write_module_plan(region, plan)
    f_kc = mf.MOLINKForce("abi.module")
    f_kc.setModuleLibrary(a.module)
    f_kc.setModuleConfig(json.dumps({"plan_file": plan}))
    for g in region["globals"]:
        f_kc.addGlobalParameter(g, G[g])
    f_kc.setForceGroup(1)
    force_region.register_commit_check(a.module)

    def native(group):
        fa = mm.CustomAngleForce("ka*step(uu)*uu^4; uu=(theta-ata+0.02)/0.5")
        fa.addGlobalParameter("ka", G["ka"])
        fa.addGlobalParameter("ata", G["ata"])
        fa.addAngle(*ANG, [])
        fa.setUsesPeriodicBoundaryConditions(True)
        b = mm.CustomBondForce(f"{R0 ** PP!r}/({R0 ** PP!r}+r^{PP})")
        for i_ in GA:
            for j_ in GB:
                if i_ != j_:
                    b.addBond(i_, j_, [])
        b.setUsesPeriodicBoundaryConditions(True)
        fb = mm.CustomCVForce("kc*step(uu)*uu^2; uu=-(c-atc-0)/1")
        fb.addGlobalParameter("kc", G["kc"])
        fb.addGlobalParameter("atc", G["atc"])
        fb.addCollectiveVariable("c", b)
        fc = mm.CustomTorsionForce("0.5*kt*dp^2; dp=theta-att-6.283185307179586*floor((theta-att+3.141592653589793)/6.283185307179586)")
        fc.addGlobalParameter("kt", G["kt"])
        fc.addGlobalParameter("att", G["att"])
        fc.addTorsion(*PSI, [])
        fc.setUsesPeriodicBoundaryConditions(True)
        for f_ in (fa, fb, fc):
            f_.setForceGroup(group)
        return [fa, fb, fc]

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
        th = float(_axis_value(pos, "angle", ANG, bx8))
        cc = float(_axis_value(pos, "coordination", GA, bx8, {"group_b": GB, "r0": R0, "p": PP}))
        log(f"{label:>12} theta {th:.4f} (at {G['ata']:.4f}), C {cc:.3f} (at {G['atc']:.3f})")
        for g, nm in ((1, "kc"), (3, "omm")):
            de, df = abs(out[g][0] - e_ref), float(np.abs(out[g][1] - f_ref).max())
            ok = de <= ebound and (df <= noise or g == 3)
            ok_all &= ok
            results.append({"case": label, "impl": nm, "E": out[g][0], "E_ref": e_ref, "dE": de, "E_bound": ebound,
                            "max_dF": df, "F_noise2": noise, "pass": bool(ok)})
            log(f"{label:>12} {nm}: E {out[g][0]:.10f} (ref {e_ref:.10f})  dE/bound {de / max(ebound, 1e-300):.3g}  "
                f"dF/noise {df / max(noise, 1e-300):.3g}  {'PASS' if ok else 'FAIL'}")

    evaluate("initial")
    for nm, v in (("ata", th0 - 0.2), ("att", -3.1)):
        G[nm] = v
        for c in (c_mix, c_dbl):
            c.setParameter(nm, v)
    evaluate("at_changed")
    c_mix.getIntegrator().step(300)
    evaluate("300_steps")
    json.dump({"ok": bool(ok_all), "results": results}, open(os.path.join(a.out, "module_check_bias.json"), "w"),
              indent=1)
    log(f"module_check_bias {'PASS' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
