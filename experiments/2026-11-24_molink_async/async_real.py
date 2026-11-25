"""MOLINKForce 异步执行 A/B 冒烟(docs/MOLINK_ASYNC_EXECUTION_DESIGN.md §3;用户 2026-11-24"先解决 openmm-es的问题")。

体系与模块沿用 M-B 真实多模块冒烟(experiments/2026-11-22_mb_real_multimodule/mb_real.py):DHFR(PME 0.9 nm、HBonds),
  group 1  一个 MOLINKForce 两个模块:KERNELCRAFT(8 distance + 8 contact,fused)+ ost_geom_bias(hydration、q6 开 OpenMM 邻居表,
           PATHMSD、coordination、combine)
  group 2  只挂 KERNELCRAFT 的第二个 MOLINKForce(检查多个 MOLINKForce 同时异步)
两个 Context:sync(两个 MOLINKForce 都关)与 async(都开),同一 System 构造、同一积分器种子、同一初始坐标。
两个 sync Context(sync / sync2)之差作为噪声读数(重复建同一 Context 能否逐位复现),与 sync 对 async 并列报告。
CUDA 平台属性 DeterministicForces=true(mixed 精度下 OpenMM 自己的 PME 电荷分布等用浮点原子加,不设时两个同样的 Context
力就不逐位相同;第一次冒烟 runs/20261124T122138 里 group 0(纯 OpenMM)也有差异)。
判据(设计稿 §2):
  力:全部分量逐位相同(私有缓冲里是 2^32 定点整数和,汇合时整数原子加,与顺序无关);
  能量:|dE(sync, async)| ≤ 2·N + 4 ulp(|E|),N = 本精度到目前为止 sync 对 sync2 的最大能量差(单次读数会碰巧为 0:
       runs/20261124T174236 mixed 的 groups [0] 只含 OpenMM、MOLINK 根本没算,sync2 碰巧 0 ulp、async 8 ulp,判错)。依据:加进 energyBuffer[0] 的时刻变了,只差 double 加法顺序;
       OpenMM 自己跨 Context 的全体系能量就不逐位复现(runs/20261124T124007:sync 对 sync2 差 4–8 ulp),判据不能比它紧。
       2 倍与 4 ulp 是 Claude 定的余量(第一版固定 4 ulp,比噪声紧,判错);
  坐标:Langevin 200 步后逐位相同(力逐位相同 → 轨迹逐位相同)。
情形:初始(全部 groups;groups {0} / {1} / {2} 子集;只要力、只要能量);200 步;setParameter;读 checkpoint 后 100 步;
      序列化来回(async 的 XML 带 asyncExecution、sync 的不带;读回的 System 建 Context 与 async 逐位相同)。
计时:同一 Context 各 3 轮 × 2000 步(先预热 200 步),µs/步,中位数。冒烟级,只作读数。
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np

MOLINK = "/home/ruigengji/molink"
OMES = "/home/ruigengji/openmm-ES"
MBREAL = os.path.join(MOLINK, "experiments/2026-11-22_mb_real_multimodule")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--kc-module", required=True)
    ap.add_argument("--precisions", default="mixed,double")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--high-priority", action="store_true", help="async 的侧流用最高优先级(setAsyncStreamHighPriority)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "async_real.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    for p in (os.path.join(OMES, "src"), MOLINK, os.path.join(MOLINK, "compiler"), MBREAL):
        sys.path.insert(0, p)
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    import openmmtools
    from om_sampling.spec import config_from_dict
    from om_sampling.runtime.molink_force import PathAMolink, molinkforce, module_library
    from kernelcraft.runtime import force_region
    from mb_real import copy_module, dhfr_cv_config, kc_spec
    mf = molinkforce()
    log(f"molinkforce {mf.__file__}; ost_geom_bias {module_library('ost_geom_bias')}; kernelcraft {a.kc_module}")

    data = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
    prm = app.AmberPrmtopFile(os.path.join(data, "JAC.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(data, "JAC.inpcrd"))
    pos = np.array(crd.positions.value_in_unit(u.nanometer))
    bv = crd.boxVectors.value_in_unit(u.nanometer)
    box = np.array([bv[0].x, bv[1].y, bv[2].z])
    n = len(pos)
    cvs, biases, counts = dhfr_cv_config(prm, pos, 4)
    cfg = config_from_dict({"system": {"loader": "amber", "prmtop": os.path.join(data, "JAC.prmtop"),
                                       "crd": os.path.join(data, "JAC.inpcrd")},
                            "cvs": cvs, "biases": biases, "run": {}})
    spec, gmap = kc_spec(prm, pos, box, n, 8, 8)
    r = force_region.export(copy.deepcopy(spec), fuse=True, globals_map=gmap)
    plan = os.path.join(a.out, "plan_fused.txt")
    force_region.write_module_plan(r, plan)
    kc_globals = [(g, next(q["default"] for q in r["params"] if q["global"] == k)) for k, g in enumerate(r["globals"])]
    log(f"geom CVs {counts}; kernelcraft launches {len(r['launches'])}, globals {len(kc_globals)}")

    def kc_force(group, asyn):
        f = mf.MOLINKForce("abi.module")
        f.setModuleLibrary(a.kc_module)
        f.setModuleConfig(json.dumps({"plan_file": plan}))
        for g, d in kc_globals:
            f.addGlobalParameter(g, d)
        f.setForceGroup(group)
        f.setAsyncExecution(asyn)
        if asyn and a.high_priority:
            f.setAsyncStreamHighPriority(True)
        return f

    def build_system(asyn):
        s = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
        geom = PathAMolink(cfg.cvs, cfg.biases, s, prm.topology, force_group=3, readout_device="cpu",
                           hydration_neighbor_list=True, steinhardt_neighbor_list=True)
        merged = kc_force(1, asyn)
        copy_module(geom.force, merged)
        gk = geom.force.getGlobalParameterName(0)
        # PathAMolink 自己 addForce 了 geom.force(group 3):去掉,只留合并的那个(内容已拷进 merged 的模块 1)
        g3 = [i for i in range(s.getNumForces()) if s.getForce(i).getForceGroup() == 3]
        assert len(g3) == 1, g3
        s.removeForce(g3[0])
        s.addForce(merged)
        s.addForce(kc_force(2, asyn))
        return s, gk

    plat = mm.Platform.getPlatformByName("CUDA")
    ok_all = True
    timing = {}
    for prec in a.precisions.split(","):
        noise = [0.0]  # 本精度 sync 对 sync2 的最大能量差
        ctx = {}
        for name, asyn in (("sync", False), ("sync2", False), ("async", True)):
            s, gk = build_system(asyn)
            integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
            integ.setRandomNumberSeed(20261124)
            c = mm.Context(s, integ, plat, {"Precision": prec, "DeterministicForces": "true"})
            c.setPeriodicBoxVectors(*bv)
            c.setPositions(pos * u.nanometer)
            ctx[name] = (c, integ, s)
        cs, ca, c2r = ctx["sync"][0], ctx["async"][0], ctx["sync2"][0]

        def state(c, groups=None, forces=True, energy=True):
            kw = {} if groups is None else {"groups": set(groups)}
            st = c.getState(getEnergy=energy, getForces=forces, **kw)
            e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) if energy else None
            f = np.array(st.getForces().value_in_unit(u.kilojoule_per_mole / u.nanometer)) if forces else None
            return e, f

        def compare(label, groups=None, forces=True, energy=True):
            nonlocal ok_all
            e1, f1 = state(cs, groups, forces, energy)
            e2, f2 = state(ca, groups, forces, energy)
            e3, f3 = state(c2r, groups, forces, energy)
            msg, ok = [], True
            if forces:
                nd = int(np.count_nonzero(f1 != f2))
                nr = int(np.count_nonzero(f1 != f3))
                ok = ok and nd == 0
                msg.append(f"force components differing {nd}/{f1.size} (max|dF| {np.abs(f1 - f2).max():.3g}, "
                           f"max|F| {np.abs(f1).max():.3g}) [sync vs sync2: {nr}]")
            if energy:
                ulp = np.spacing(max(abs(e1), abs(e2)))
                de = abs(e1 - e2)
                noise[0] = max(noise[0], abs(e1 - e3))
                ok = ok and de <= 2 * noise[0] + 4 * ulp
                msg.append(f"E sync {e1:.15g} async {e2:.15g} |dE| {de:.3g} = {de / ulp:.1f} ulp "
                           f"[sync vs sync2: {abs(e1 - e3) / ulp:.1f} ulp]")
            ok_all = ok_all and ok
            log(f"[{prec}] {label} groups={sorted(groups) if groups else 'all'}: {'; '.join(msg)} -> {'PASS' if ok else 'FAIL'}")

        def compare_positions(label):
            nonlocal ok_all
            p1 = np.array(cs.getState(getPositions=True).getPositions().value_in_unit(u.nanometer))
            p2 = np.array(ca.getState(getPositions=True).getPositions().value_in_unit(u.nanometer))
            p3 = np.array(c2r.getState(getPositions=True).getPositions().value_in_unit(u.nanometer))
            nd = int(np.count_nonzero(p1 != p2))
            log(f"[{prec}] {label}: [sync vs sync2: {int(np.count_nonzero(p1 != p3))} position components differ]")
            ok_all = ok_all and nd == 0
            log(f"[{prec}] {label}: position components differing {nd}/{p1.size} (max|dx| {np.abs(p1 - p2).max():.3g} nm) "
                f"-> {'PASS' if nd == 0 else 'FAIL'}")

        compare("initial")
        for g in ({0}, {1}, {2}, {1, 2}):
            compare("initial", g)
        compare("initial forces only", None, True, False)
        compare("initial energy only", None, False, True)
        for name in ("sync", "sync2", "async"):
            ctx[name][1].step(200)
        compare_positions("after 200 Langevin steps")
        compare("after 200 Langevin steps")
        for c in (cs, ca, c2r):
            c.setParameter("kd0", 3.0 * c.getParameter("kd0"))
            c.setParameter(gk, 4.0 * c.getParameter(gk))
        compare(f"after setParameter(kd0 x3, {gk} x4)")
        cks = [c.createCheckpoint() for c in (cs, ca, c2r)]
        for name in ("sync", "async", "sync2"):
            ctx[name][1].step(50)
        for c, ck in zip((cs, ca, c2r), cks):
            c.loadCheckpoint(ck)
        for name in ("sync", "async", "sync2"):
            ctx[name][1].step(100)
        compare_positions("loadCheckpoint + 100 steps")
        compare("loadCheckpoint + 100 steps")

        # 序列化来回(只做一次精度即可):async 的 XML 两个 MOLINKForce 都带 asyncExecution、sync 的不带;
        # 两份 XML 各建一个新 Context,用同一组坐标、同样的参数,力逐位相同(第一版拿新建 Context 和积分过的比,判错)
        if prec == a.precisions.split(",")[0]:
            xs = mm.XmlSerializer.serialize(ctx["sync"][2])
            xa = mm.XmlSerializer.serialize(ctx["async"][2])
            flag_ok = ("asyncExecution" not in xs) and (xa.count('asyncExecution="1"') == 2)
            if a.high_priority:
                flag_ok = flag_ok and xa.count('asyncHighPriority="1"') == 2 and "asyncHighPriority" not in xs
            st = cs.getState(getPositions=True)
            fresh = []
            for xml in (xs, xa):
                s2 = mm.XmlSerializer.deserialize(xml)
                integ2 = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
                c2 = mm.Context(s2, integ2, plat, {"Precision": prec, "DeterministicForces": "true"})
                c2.setPeriodicBoxVectors(*st.getPeriodicBoxVectors())
                c2.setPositions(st.getPositions())
                c2.setParameter("kd0", cs.getParameter("kd0"))
                c2.setParameter(gk, cs.getParameter(gk))
                fresh.append((np.array(c2.getState(getForces=True).getForces().value_in_unit(
                    u.kilojoule_per_mole / u.nanometer)), c2, integ2, s2))
            nd = int(np.count_nonzero(fresh[0][0] != fresh[1][0]))
            ok = flag_ok and nd == 0
            ok_all = ok_all and ok
            log(f"[{prec}] serialization: sync XML has no asyncExecution, async XML has it on both Forces: {flag_ok}; "
                f"fresh Contexts from sync / async XML, same positions: force components differing {nd} -> "
                f"{'PASS' if ok else 'FAIL'}")
            del fresh

        # 计时(冒烟级读数)
        for name in ("sync", "async"):
            c, integ, _ = ctx[name]
            integ.step(200)
            c.getState(getEnergy=True)
            per = []
            for _ in range(a.rounds):
                t = time.perf_counter()
                integ.step(a.steps)
                c.getState(getEnergy=True)  # 同步
                per.append((time.perf_counter() - t) / a.steps * 1e6)
            timing[f"{prec}/{name}"] = per
            log(f"[{prec}] timing {name}: " + ", ".join(f"{x:.1f}" for x in per) + f" µs/step (median {np.median(per):.1f})")
        d = np.median(timing[f"{prec}/sync"]) - np.median(timing[f"{prec}/async"])
        log(f"[{prec}] async saves {d:.1f} µs/step (median sync - median async)")
        del ctx, cs, ca, c2r
    with open(os.path.join(a.out, "timing.json"), "w") as fh:
        json.dump(timing, fh, indent=1)
    log("ALL PASS" if ok_all else "SOME FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
