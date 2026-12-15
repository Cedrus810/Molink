"""gyration(回转半径,ABI 15,2026-12-16;用户:"继续做就行了")经 molink.forces 入口 kernelcraft_region 进真 OpenMM,
vs 原生 CustomCVForce(CustomExternalForce 求和)。

体系 PTP1B closed(equil_state.xml)。组 = 原子 2900–3099 的重原子。KERNELCRAFT 两项(entry 的 build,force group 1):
  a. cv_bias gyration,weights_file = "@mass"(entry 从 System 取质量),harmonic κ = 300,at = Rg_m0 + 0.05(全局参数 ka / ata)
  b. cv_table_bias gyration,等权,1D 自然样条 [Rg0 − 0.3, Rg0 + 0.3]、30 节点
原生(group 3):CVs Σm x、Σm y、Σm z、Σm|r|²(CustomExternalForce;质量按取值分组写成表达式常数,见 sums),
R_g² = Σm|r|²/M − |Σm r|²/M²;
等权同理(m = 1),表用 Continuous1DFunction + min(max())。原生不做 PBC 补全(初态蛋白完整)。
参照 = 原生在 double Context;判据同 M-D 第一段(用户 2026-11-20 同意)。检查点:初态;改 ata 后;Langevin 300 步后。冒烟级。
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
    logf = open(os.path.join(a.out, "module_check_gyr.log"), "a")

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    import full_job as fj
    import openmm as mm
    import openmm.unit as u
    from kernelcraft.operators.oracle.cv import _axis_value
    from kernelcraft.lowering import templates as tpl
    from kernelcraft.runtime import table_spline as ts
    from molink.forces.entries import kernelcraft_region as kr
    from molink.runtime import commit_checks
    _mm, _u, make_system, state0, _rows, _ro, _s0, _box, n, _ = fj.setup(a, log)
    sys0 = make_system()
    grp = [i for i in range(2900, 3100) if sys0.getParticleMass(i).value_in_unit(u.dalton) > 2.0]
    mass = np.asarray([sys0.getParticleMass(i).value_in_unit(u.dalton) for i in grp])
    pos0 = np.asarray(state0.getPositions(asNumpy=True).value_in_unit(u.nanometer))
    bx8 = [8.0, 8.0, 8.0]
    rgm0 = float(_axis_value(pos0, "gyration", grp, bx8, {"weights": mass}))
    rg0 = float(_axis_value(pos0, "gyration", grp, bx8, {"weights": None}))
    log(f"group {len(grp)} heavy atoms; Rg_mass0 {rgm0:.5f} nm, Rg_equal0 {rg0:.5f} nm")
    G = {"ka": 300.0, "ata": rgm0 + 0.05}
    LO, HI, NX = rg0 - 0.3, rg0 + 0.3, 30
    gx = np.linspace(LO, HI, NX)
    vals = 4.0 * np.cos(6.0 * (gx - LO)) + 10.0 * (gx - rg0) ** 2
    np.save(os.path.join(a.out, "gyr_coeffs.npy"), ts.coefficients(vals, [NX], [LO, HI], periodic=False))
    inst = {"base_dir": a.out, "module": a.module, "fuse": False, "force_group": 1,
            "globals_map": {"a.k": "ka", "a.at": "ata"}, "globals": dict(G),
            "operators": [
                {"name": "a", "type": "cv_bias",
                 "params": {"kind": "gyration", "atoms": {"indices": grp}, "weights_file": "@mass",
                            "func": "harmonic", "k": G["ka"], "at": G["ata"]}},
                {"name": "b", "type": "cv_table_bias",
                 "params": {"kind": "gyration", "atoms": {"indices": grp}, "lo": LO, "hi": HI, "periodic": 0, "nx": NX,
                            "table": "gyr", "coeff_file": "gyr_coeffs.npy"}}]}
    (f_kc,) = kr.build(inst, sys0)
    f_kc.setForceGroup(1)
    assert np.array_equal(np.load(os.path.join(a.out, "a.weights_file.mass.npy")), mass)
    (_k, _a, _l, _h, CLO, CHI, _e), = tpl.table_axes(inst["operators"][1]["params"], a.out)

    def sums(weights, tag):
        """CV 名 → CustomExternalForce。权重按取值分组、写成表达式里的双精度常数:逐粒子参数在 CUDA 上可能按 float 存
        (第一次运行 double Context 对 oracle 一直差约 4.5e-7,R_g² 的相消把质量的 float 舍入放大),不当参照用。
        返回 ([(cv 名, force)], {"x": "x<tag>0+x<tag>1+…", …})。"""
        out, expr = [], {}
        uniq = sorted(set(float(w) for w in weights))
        for nm, ex in (("x", "x"), ("y", "y"), ("z", "z"), ("q", "x^2+y^2+z^2")):
            names = []
            for k, wv in enumerate(uniq):
                e = mm.CustomExternalForce(f"{wv!r}*({ex})")
                for i, w in zip(grp, weights):
                    if float(w) == wv:
                        e.addParticle(i, [])
                out.append((f"{nm}{tag}{k}", e))
                names.append(f"{nm}{tag}{k}")
            expr[nm] = "(" + "+".join(names) + ")"
        return out, expr

    def native(group):
        M, N = float(mass.sum()), float(len(grp))
        cva, ea = sums(mass, "m")
        fa = mm.CustomCVForce(f"0.5*ka*(sqrt({ea['q']}/{M!r} - ({ea['x']}^2+{ea['y']}^2+{ea['z']}^2)/{M * M!r})-ata)^2")
        fa.addGlobalParameter("ka", G["ka"])
        fa.addGlobalParameter("ata", G["ata"])
        for nm, e in cva:
            fa.addCollectiveVariable(nm, e)
        cvb, eb = sums(np.ones(len(grp)), "e")
        fb = mm.CustomCVForce(f"tab(min(max(sqrt({eb['q']}/{N!r} - ({eb['x']}^2+{eb['y']}^2+{eb['z']}^2)/{N * N!r}), "
                              f"{CLO!r}), {CHI!r}))")
        fb.addTabulatedFunction("tab", mm.Continuous1DFunction(list(vals), LO, HI))
        for nm, e in cvb:
            fb.addCollectiveVariable(nm, e)
        for f_ in (fa, fb):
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
        rm = float(_axis_value(pos, "gyration", grp, bx8, {"weights": mass}))
        rq = float(_axis_value(pos, "gyration", grp, bx8, {"weights": None}))
        log(f"{label:>12} Rg_mass {rm:.5f} (at {G['ata']:.5f}), Rg_equal {rq:.5f} (grid [{LO:.4f}, {HI:.4f}])")
        # 诊断(不作判据):float64 oracle 分别用 getState 的位置(mixed 下含修正项,double 参照用的就是它)和 float32 舍入
        # 后的位置(力 kernel 读的 posq);看 kc 与 double 参照之差有多少来自 mixed 的位置输入
        from kernelcraft.operators import oracle as orc
        for tag, xin in (("pos64", pos), ("pos32", pos.astype(np.float32).astype(np.float64))):
            eo, fo = 0.0, np.zeros_like(pos)
            for o in inst["operators"]:
                p = dict(o["params"])
                if p.get("weights_file") == "@mass":
                    p["weights_file"] = "a.weights_file.mass.npy"
                if o["name"] == "a":
                    p["at"] = G["ata"]
                r = orc.evaluate(o["type"], p, xin, box=np.asarray(bx8), base_dir=a.out)
                eo, fo = eo + r["energy"], fo + r["forces"]
            log(f"{label:>12} diag oracle({tag}): kc |dE| {abs(out[1][0] - eo):.3g} max|dF| {np.abs(out[1][1] - fo).max():.3g}; "
                f"double ctx |dE| {abs(e_ref - eo):.3g} max|dF| {np.abs(f_ref - fo).max():.3g}  (max|F| {np.abs(fo).max():.3g})")
        for g, nm in ((1, "kc"), (3, "omm")):
            de, df = abs(out[g][0] - e_ref), float(np.abs(out[g][1] - f_ref).max())
            ok = de <= ebound and (df <= noise or g == 3)
            ok_all &= ok
            results.append({"case": label, "impl": nm, "E": out[g][0], "E_ref": e_ref, "dE": de, "E_bound": ebound,
                            "max_dF": df, "F_noise2": noise, "pass": bool(ok)})
            log(f"{label:>12} {nm}: E {out[g][0]:.10f} (ref {e_ref:.10f})  dE/bound {de / max(ebound, 1e-300):.3g}  "
                f"dF/noise {df / max(noise, 1e-300):.3g}  {'PASS' if ok else 'FAIL'}")

    evaluate("initial")
    G["ata"] = rgm0 - 0.04
    for c in (c_mix, c_dbl):
        c.setParameter("ata", G["ata"])
    evaluate("at_changed")
    c_mix.getIntegrator().step(300)
    evaluate("300_steps")
    json.dump({"ok": bool(ok_all), "group_size": len(grp), "results": results},
              open(os.path.join(a.out, "module_check_gyr.json"), "w"), indent=1)
    log(f"module_check_gyr {'PASS' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
