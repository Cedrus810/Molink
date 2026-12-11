"""2026-12-08 由 experiments/2026-11-23_md2_torsion/ptp1b_c2.py 复制:加 kcb 臂(融合、torsion_cse=False = ABI 12 的 batch
计划),kcf 现在是 torsion 共享计划(ABI 13,CSE lowering);openmm-ES 的 layer_C2.yaml 已不在,CV 改读 11-23 的 cvs.json,
所以去掉 ost_geom_bias 臂与 decide 三方自选(下面原说明里的 ost / decide 两项不再执行);其余不变。用户 2026-12-08:"然后 我们没啥事儿补一补代码"。

M-D 第二段示范:PTP1B C2 层的 20 个 CV(8 个二面角 + 12 个 cos / sin),KERNELCRAFT vs OpenMM 原生 vs ost_geom_bias(180)。

用户 2026-11-23:"molink 做"二面角 + cos / sin"示范"。
CV 与偏置照搬 openmm-ES experiments/2026-11-22_ptp1b_cv/layer_C2.yaml(用 openmm-ES 自己的 config_from_dict + resolve 解析原子,
保证同一组原子;只取 C2 新增的 20 个 CV,dwpd / rwpd 不在本示范里),冻结谐振偏置 κ = 1、中心照 layer_C2。
体系:openmm-ES experiments/2026-11-22_ptp1b_system/closed(system.xml + start.pdb,48,652 原子,8 nm 正交盒)。

四种实现,每种一个 force group:
  1 kcf  KERNELCRAFT 融合计划(cv_torsion_bias × 20,cost.select 用本机标定)经 libkernelcraft_module.so(ABI 12)
  2 kcu  KERNELCRAFT 不融合计划
  3 omm  OpenMM 原生:二面角 CustomTorsionForce(周期折回);cos / sin 每个一个 CustomCVForce(CV = CustomTorsionForce theta)
  4 ost  openmm-ES 的 ost_geom_bias(build/molink 默认 0.8.15),PathAMolink 建
正确性(同 M-D 第一段的判据):参照 = omm 在 double Context 里的结果;能量 |dE| ≤ √3·2⁻²⁴·max|x|·Σ‖F_i‖(float 坐标一阶舍入上界,
用户 2026-11-20 同意);力 max|dF| ≤ 2 × max|F_omm,mixed − F_omm,double|。初始构型与 Langevin 200 步后各查一次。
计时:base / kcf / kcu / omm / ost 各一个 Context,与 base 配对,每轮打乱;报每步附加 µs 与 95% bootstrap 区间。
最后:region_bench.decide(force_benchmark,OpenMMHarness,备选 omm 与 ost)在 OpenMM 里三方自选一次。
冒烟级,不可续跑。用法:python ptp1b_c2.py --out DIR --module SO --calib-dir DIR [--rounds 10 --steps 2000]
"""
import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np

MOLINK, OMES = "/home/ruigengji/molink", "/home/ruigengji/openmm-ES"
for _p in (os.path.join(OMES, "src"), MOLINK, os.path.join(MOLINK, "compiler")):
    sys.path.insert(0, _p)

CVS_JSON = os.path.join(MOLINK, "experiments/2026-11-23_md2_torsion/ptp1b_20261123T175232/cvs.json")
SYSDIR = os.path.join(OMES, "experiments/2026-11-22_ptp1b_system/closed")
C2_NEW = 20  # layer_C2 的第 3–22 个 CV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--module", required=True)
    ap.add_argument("--calib-dir", required=True)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=500)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "ptp1b_c2.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    from om_sampling.runtime.molink_force import molinkforce
    from kernelcraft.analysis import calib_cache, cse
    from kernelcraft.analysis.build import build_step_ir
    from kernelcraft.backends.cuda import binding_table as bt
    from kernelcraft.runtime import force_region

    mf = molinkforce()
    lib = bt.load()
    consts, cinfo = calib_cache.load_or_calibrate(lib, a.calib_dir, log=log)

    # ---------------- CV 与偏置:openmm-ES 的 layer_C2.yaml 已不在(2026-12-08 查),改读 11-23 那次用 openmm-ES 解析好的 20 行
    # (cvs.json:name, atoms4, func, n, x0, c, k, at);体系同 11-23:openmm-ES 2026-11-22_ptp1b_system/closed 的 system.xml + start.pdb
    rows = [tuple(r) for r in json.load(open(CVS_JSON))]
    pdb = app.PDBFile(os.path.join(SYSDIR, "start.pdb"))
    xml = open(os.path.join(SYSDIR, "system.xml")).read()
    make_system = lambda: mm.XmlSerializer.deserialize(xml)
    n = pdb.topology.getNumAtoms()
    log(f"PTP1B C2: {len(rows)} CVs ({sum(r[2] == 'none' for r in rows)} torsions, "
        f"{sum(r[2] != 'none' for r in rows)} cos/sin); atoms {n}; calib {cinfo['action']} {cinfo['path']}")
    json.dump(rows, open(os.path.join(a.out, "cvs.json"), "w"), indent=1)

    box_vec = pdb.topology.getPeriodicBoxVectors()
    bnm = box_vec.value_in_unit(u.nanometer)
    box = [float(bnm[0][0]), float(bnm[1][1]), float(bnm[2][2])]

    # ---------------- KERNELCRAFT spec
    ops = [{"name": nm, "type": "cv_torsion_bias", "kind": "force_provider",
            "params": {"atoms": {"indices": list(at4)}, "func": f, "n": nn, "x0": x0, "c": cc, "k": k, "at": c0},
            "inputs": [{"buffer": "positions", "epoch": "t"}],
            "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}
           for nm, at4, f, nn, x0, cc, k, c0 in rows]
    spec = {"schema_version": "0", "run_identity": {"run_id": "ptp1b-c2-torsion"},
            "system": {"n_particles": n, "pbc": True, "box": box, "topology": {"bonds": [], "exclusions": "1-2"},
                       "masses": {"file": "masses.npy"}, "initial_state": {"file": "state_step0.npz"}},
            "contract": {"units": {"length": "nm", "energy": "kJ/mol", "time": "ps"},
                         "precision": {"policy": "float64"}, "operators_declared": [o["name"] for o in ops]},
            "operators": ops, "integrator": {"type": "velocity_verlet", "dt_ps": 0.002},
            "execution": {"trace": {k: False for k in ("dot", "json_ir", "timeline", "buffer_lifetimes", "write_counts")},
                          "determinism_level": "run_to_run"},
            "validation": {"oracle": ["cpu_fp64"], "nve_steps": 1,
                           "tolerance_policy": {"path": "tolerance/kernelcraft-v0/base.json", "version": "0.1.0"},
                           "compare_intermediates": True}}
    rep = cse.report(build_step_ir(copy.deepcopy(spec)), True)
    log(f"CSE report: {rep['kinds']}")
    regions = {"kcf": force_region.export(copy.deepcopy(spec), fuse=True, cost_consts=consts, torsion_cse=True),
               "kcb": force_region.export(copy.deepcopy(spec), fuse=True, cost_consts=consts, torsion_cse=False),
               "kcu": force_region.export(copy.deepcopy(spec), fuse=False)}
    log("kcf cse lowered: " + json.dumps(regions["kcf"]["explain"].get("cse", {}).get("lowered")))
    for k_, r in regions.items():
        log(f"{k_}: launches {len(r['launches'])}, kernels {r['explain']['kernels_per_region']}")
    json.dump({k_: r["explain"] for k_, r in regions.items()}, open(os.path.join(a.out, "explain.json"), "w"),
              indent=1, ensure_ascii=False, default=str)

    def kc_force(tag, group=None):
        path = os.path.join(a.out, f"plan_{tag}.txt")
        force_region.write_module_plan(regions[tag], path)
        f = mf.MOLINKForce("abi.module")
        f.setModuleLibrary(a.module)
        f.setModuleConfig(json.dumps({"plan_file": path}))
        if group is not None:
            f.setForceGroup(group)
        return [f]

    def omm_forces(group=None):
        out = []
        for nm, at4, f, nn, x0, cc, k, c0 in rows:
            if f == "none":
                t = mm.CustomTorsionForce(f"0.5*{k!r}*dp^2; dp=theta-({c0!r})-6.283185307179586*"
                                          f"floor((theta-({c0!r})+3.141592653589793)/6.283185307179586)")
                t.addTorsion(*at4, [])
                t.setUsesPeriodicBoundaryConditions(True)
                fr = t
            else:
                inner = mm.CustomTorsionForce("theta")
                inner.addTorsion(*at4, [])
                inner.setUsesPeriodicBoundaryConditions(True)
                fr = mm.CustomCVForce(f"0.5*{k!r}*({cc!r}*{f}({nn}*(phi-({x0!r})))-({c0!r}))^2")
                fr.addCollectiveVariable("phi", inner)
            if group is not None:
                fr.setForceGroup(group)
            out.append(fr)
        return out

    plat = mm.Platform.getPlatformByName("CUDA")

    def context(forces, precision="mixed", seed=20261123):
        s = make_system()
        for fr in forces:
            s.addForce(fr)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(seed)
        c = mm.Context(s, integ, plat, {"Precision": precision})
        c.setPeriodicBoxVectors(*box_vec)
        c.setPositions(pdb.positions)
        c.setVelocitiesToTemperature(300 * u.kelvin, seed)
        return c

    # ---------------- 正确性
    groups = {"kcf": 1, "kcu": 2, "omm": 3, "kcb": 5}  # ost_geom_bias 这次不跑(openmm-ES 配置已不在)
    c_mix = context(kc_force("kcf", 1) + kc_force("kcu", 2) + omm_forces(3) + kc_force("kcb", 5))
    c_dbl = context(omm_forces(3), "double")

    def ef(c, g):
        st = c.getState(getEnergy=True, getForces=True, groups={g})
        return (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                np.array(st.getForces().value_in_unit(u.kilojoule_per_mole / u.nanometer)))

    ok_all = True
    for label in ("initial", "after 200 Langevin steps"):
        if label != "initial":
            c_mix.getIntegrator().step(200)
        x = c_mix.getState(getPositions=True).getPositions(asNumpy=True)
        c_dbl.setPositions(x)
        er, fr_ = ef(c_dbl, 3)
        _em, fm = ef(c_mix, 3)
        noise_f = max(float(np.abs(fm - fr_).max()), 1e-12)
        xa = np.asarray(x.value_in_unit(u.nanometer))
        bound = np.sqrt(3.0) * 2.0 ** -24 * float(np.abs(xa).max()) * float(np.linalg.norm(fr_, axis=1).sum())
        for tag, g in groups.items():
            e, f = ef(c_mix, g)
            de, df = abs(e - er), float(np.abs(f - fr_).max())
            ok = de <= bound and df <= 2 * noise_f
            ok_all = ok_all and ok
            log(f"{label}: {tag} E {e:.10g} vs omm(double) {er:.10g}: |dE| {de:.3g} (bound {bound:.3g}, ratio "
                f"{de / bound:.3f}); max|dF| {df:.3g} (2 x noise {2 * noise_f:.3g}); max|F| {np.abs(fr_).max():.3g} "
                f"-> {'PASS' if ok else 'FAIL'}")
        e1, f1 = ef(c_mix, 1)
        e5, f5 = ef(c_mix, 5)
        log(f"{label}: kcf (shared) vs kcb (batch) directly: |dE| {abs(e1 - e5):.3g}, max|dF| {float(np.abs(f1 - f5).max()):.3g}")
    del c_mix, c_dbl
    log("CORRECTNESS " + ("ALL PASS" if ok_all else "SOME FAIL"))

    # ---------------- 计时
    builders = {"kcf": lambda: kc_force("kcf"), "kcb": lambda: kc_force("kcb"), "kcu": lambda: kc_force("kcu"),
                "omm": omm_forces}
    ctxs = {"base": context([])}
    for k_, b in builders.items():
        ctxs[k_] = context(b())
    for c in ctxs.values():
        c.getIntegrator().step(a.warmup)
        c.getState(getVelocities=True)
    names = list(ctxs)
    ms = {k_: [] for k_ in names}
    rng = random.Random(20261123)
    for r in range(a.rounds):
        order = names[:]
        rng.shuffle(order)
        for k_ in order:
            c = ctxs[k_]
            c.getState(getVelocities=True)
            t = time.perf_counter()
            c.getIntegrator().step(a.steps)
            c.getState(getVelocities=True)
            ms[k_].append((time.perf_counter() - t) / a.steps * 1e6)
        log(f"round {r + 1}/{a.rounds}: " + ", ".join(f"{k_} {ms[k_][-1]:.1f}" for k_ in names))
    del ctxs
    boot = np.random.default_rng(20261123)
    base = np.array(ms["base"])
    add = {}
    for k_ in builders:
        dd = np.array(ms[k_]) - base
        bs = [boot.choice(dd, len(dd)).mean() for _ in range(2000)]
        add[k_] = {"mean_us": float(dd.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        log(f"{k_}: +{dd.mean():.1f} µs/step [{add[k_]['ci95'][0]:.1f}, {add[k_]['ci95'][1]:.1f}]")
    log(f"base median {np.median(base):.1f} µs/step")
    dd = np.array(ms["kcf"]) - np.array(ms["kcb"])
    bs = [boot.choice(dd, len(dd)).mean() for _ in range(2000)]
    add["kcf_minus_kcb"] = {"mean_us": float(dd.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    log(f"kcf - kcb (shared - batch): {dd.mean():+.2f} µs/step [{add['kcf_minus_kcb']['ci95'][0]:.2f}, {add['kcf_minus_kcb']['ci95'][1]:.2f}]")

    json.dump({"add_us": add, "ms": ms, "cse": rep, "correct": ok_all, "calib": cinfo},
              open(os.path.join(a.out, "ptp1b_c2.json"), "w"), indent=1, ensure_ascii=False, default=str)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
