"""cv_rmsd_bias 进真 OpenMM(ABI 15 模块)vs OpenMM 原生 RMSDForce(等权、最优叠合)+ CustomCVForce 谐振。

用户 2026-12-15:"我们今天和明天主要工作是增加功能"。体系 PTP1B closed(equil_state.xml);组 = 原子 2900–3099 中的重原子
(按质量 > 2 选,原 System 序,约 100 个);参考结构 = 初态组坐标加 0.05 nm 噪声后整体转动、平移。
U = ½k(s − at)²,k = 2000 kJ/mol/nm²,at 由全局参数 rmsd_at 给(初始 0.02,中途改成 0.08 检查绑定)。
OpenMM RMSDForce 不做 PBC 补全,用的是 Context 里未折回的坐标;KERNELCRAFT 按组内次序链式补全。蛋白在初态里是完整的、
相邻组原子相距远小于半盒长,所以两者应一致。
force group:1 = KERNELCRAFT,3 = 原生;参照 = 原生在 double Context。判据同 M-D 第一段(用户 2026-11-20 同意)。
检查点:初态;改 at 之后;Langevin 300 步之后。冒烟级,不可续跑。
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
    logf = open(os.path.join(a.out, "module_check_rmsd.log"), "a")

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    import full_job as fj
    import openmm as mm
    import openmm.unit as u
    from kernelcraft.runtime import force_region
    from molink.runtime import commit_checks
    mf = fj.load_molinkforce(a.molink_build)
    _mm, _u, make_system, state0, rows, _ro, s0, box, n, _ = fj.setup(a, log)
    sys0 = make_system()
    group = [i for i in range(2900, 3100) if sys0.getParticleMass(i).value_in_unit(u.dalton) > 2.0]
    pos0 = np.asarray(state0.getPositions(asNumpy=True).value_in_unit(u.nanometer))
    rng = np.random.default_rng(20261215)
    y = pos0[group] + rng.normal(scale=0.05, size=(len(group), 3))
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    R = np.eye(3) + math.sin(0.9) * K + (1 - math.cos(0.9)) * K @ K
    ref = y @ R.T + np.array([0.4, -0.7, 1.1])
    np.save(os.path.join(a.out, "ref.npy"), ref)
    log(f"group: {len(group)} heavy atoms in 2900..3099")
    kap, at0 = 2000.0, 0.02

    op = {"name": "rm", "type": "cv_rmsd_bias", "kind": "force_provider",
          "params": {"group": {"indices": group}, "ref_file": "ref.npy", "k": kap, "at": at0},
          "inputs": [{"buffer": "positions", "epoch": "t"}],
          "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}
    spec, _g = fj.kc_spec(rows[:1], s0[:1], n, box)
    spec["operators"], spec["contract"]["operators_declared"] = [op], ["rm"]
    region = force_region.export(spec, base_dir=a.out, fuse=False, globals_map={"rm.at": "rmsd_at"})
    plan = os.path.join(a.out, "plan_rmsd.txt")
    force_region.write_module_plan(region, plan)
    f_kc = mf.MOLINKForce("abi.module")
    f_kc.setModuleLibrary(a.module)
    f_kc.setModuleConfig(json.dumps({"plan_file": plan}))
    f_kc.addGlobalParameter("rmsd_at", at0)
    f_kc.setForceGroup(1)
    force_region.register_commit_check(a.module)

    def native(group_no):
        full = [mm.Vec3(0, 0, 0)] * n
        for k_, i in enumerate(group):
            full[i] = mm.Vec3(*ref[k_])
        r = mm.RMSDForce(full, group)
        cv = mm.CustomCVForce(f"0.5*{kap!r}*(r-rmsd_at)^2")
        cv.addGlobalParameter("rmsd_at", at0)
        cv.addCollectiveVariable("r", r)
        cv.setForceGroup(group_no)
        return cv

    c_mix = fj.make_context(mm, u, make_system, state0, [f_kc, native(3)])
    c_dbl = fj.make_context(mm, u, make_system, state0, [native(3)], "double")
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
        for g, nm in ((1, "kc"), (3, "omm")):
            de, df = abs(out[g][0] - e_ref), float(np.abs(out[g][1] - f_ref).max())
            ok = de <= ebound and (df <= noise or g == 3)
            ok_all &= ok
            results.append({"case": label, "impl": nm, "E": out[g][0], "E_ref": e_ref, "dE": de, "E_bound": ebound,
                            "max_dF": df, "F_noise2": noise, "max_F": float(np.abs(f_ref).max()), "pass": bool(ok)})
            log(f"{label:>12} {nm}: E {out[g][0]:.10f} (ref {e_ref:.10f})  dE/bound {de / max(ebound, 1e-300):.3g}  "
                f"dF/noise {df / max(noise, 1e-300):.3g}  {'PASS' if ok else 'FAIL'}")

    evaluate("initial")
    for c in (c_mix, c_dbl):
        c.setParameter("rmsd_at", 0.08)
    evaluate("at_0.08")
    c_mix.getIntegrator().step(300)
    evaluate("300_steps")
    json.dump({"ok": bool(ok_all), "group_size": len(group), "results": results},
              open(os.path.join(a.out, "module_check_rmsd.json"), "w"), indent=1)
    log(f"module_check_rmsd {'PASS' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
