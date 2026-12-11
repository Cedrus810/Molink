"""KERNELCRAFT 宿主边界(2026-12-09;docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md §2 第 3 条):在真 OpenMM 里核对
libkernelcraft_module.so 的三斜盒和设备错误回传。用户 2026-12-09:"好了我们继续 。。。"。

体系:KERNELCRAFT md64(64 个粒子)+ 键 / LJ(cutoff 0.95)/ 4 个 distance / 2 个 contact(两组不重叠)/ PTP1B C2 形状的
20 个二面角偏置(tests/md/test_torsion.py::_ops_c2_like)。一部分原子平移整数个格矢,让 CV 跨盒。
同一个 Context:group 1 = MOLINKForce("abi.module") + KERNELCRAFT 计划;group 2 = 同样的项用 OpenMM 原生力写(都开 PBC)。
判据沿用 M-D 第一段(experiments/2026-11-20_md_force_region/openmm_seam.py,用户 2026-11-20 同意):
  参照 = group 2 在 double Context 里的结果;力 max|dF| ≤ 2 × max|F_mixed − F_double|(group 2 自己的 mixed / double 差);
  能量 |dE| ≤ √3·2⁻²⁴·max|x|·Σ‖F_i‖(float 坐标舍入的一阶上界)。
--case:
  tri       三斜盒:初始、Langevin 200 步后、换一个三斜盒后各比一次
  rect      正交盒(三斜盒的对角):初始、200 步后;另把 group 1 的能量和力存成 npz,供新旧模块逐位比较
  deverr    (正交盒)把计划里一个 distance 的原子下标改成超出体系(失败输入),连续做 3 次力评估;第 1 次之后调用
            molink_kc_check_device_error(新模块才有)和 molink 的提交前检查
不可续跑(冒烟)。用法见 run_k01.sh。
"""
import argparse
import copy
import ctypes
import json
import os
import sys
import time

import numpy as np

MOLINK, OMES = "/home/ruigengji/molink", "/home/ruigengji/openmm-ES"
for _p in (os.path.join(OMES, "src"), MOLINK, os.path.join(MOLINK, "compiler"),
           os.path.join(MOLINK, "compiler/kernelcraft/tests/md")):
    sys.path.insert(0, _p)

TRI = np.array([[2.2, 0.0, 0.0], [0.7, 2.1, 0.0], [-0.8, 0.6, 2.0]])  # 同 tests/md/test_triclinic.py
TRI2 = np.array([[2.3, 0.0, 0.0], [-0.9, 2.15, 0.0], [0.5, -0.7, 2.05]])  # "换盒"用


def build(box_diag, lattice):
    from kernelcraft.verification import systems
    from test_torsion import _ops_c2_like
    spec, m, x, _v, _r = systems.md_system()
    ops = [o for o in spec["operators"] if o["type"] in ("harmonic_bond", "lj_cutoff")]

    def op(name, type_, params):
        return {"name": name, "type": type_, "kind": "force_provider", "params": params,
                "inputs": [{"buffer": "positions", "epoch": "t"}],
                "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}

    for c, (i, j) in enumerate([(0, 33), (5, 50), (12, 47), (20, 61)]):
        ops.append(op(f"cvd{c}", "cv_distance_bias", {"i": i, "j": j, "k": 50.0 + c, "d0": 0.7}))
    ops.append(op("cvc0", "cv_contact_bias", {"group_a": {"indices": list(range(0, 6))},
                                               "group_b": {"indices": list(range(30, 36))},
                                               "r0": 0.55, "p": 6, "k": 2.0, "c0": 1.0}))
    ops.append(op("cvc1", "cv_contact_bias", {"group_a": {"indices": list(range(40, 46))},
                                               "group_b": {"indices": list(range(50, 58))},
                                               "r0": 0.6, "p": 6, "k": 3.0, "c0": 2.0}))
    ops += _ops_c2_like()
    spec["operators"] = ops
    spec["contract"]["operators_declared"] = [o["name"] for o in ops]
    spec["system"]["box"] = [float(v) for v in box_diag]
    spec["execution"]["trace"] = {k: False for k in spec["execution"]["trace"]}
    rng = np.random.default_rng(20261209)
    x = x.copy()
    for i in (1, 6, 11, 26, 3, 40, 9, 17, 33, 50, 61):
        x[i] += rng.integers(-2, 3, size=3) @ lattice
    return spec, m, x


def native_forces(spec, mm, group):
    out = []
    bonds = spec["system"]["topology"]["bonds"]
    for o in spec["operators"]:
        t, p = o["type"], o["params"]
        if t == "harmonic_bond":
            f = mm.HarmonicBondForce()
            for i, j in bonds:
                f.addBond(int(i), int(j), p["r0"], p["k"])
            f.setUsesPeriodicBoundaryConditions(True)
        elif t == "lj_cutoff":
            f = mm.NonbondedForce()
            for _ in range(spec["system"]["n_particles"]):
                f.addParticle(0.0, p["sigma"], p["epsilon"])
            f.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
            f.setCutoffDistance(p["cutoff"])
            f.setUseDispersionCorrection(False)
            f.setUseSwitchingFunction(False)
            for i, j in bonds:
                f.addException(int(i), int(j), 0.0, p["sigma"], 0.0)
        elif t == "cv_distance_bias":
            f = mm.CustomBondForce(f"0.5*{p['k']!r}*(r-{p['d0']!r})^2")
            f.addBond(p["i"], p["j"], [])
            f.setUsesPeriodicBoundaryConditions(True)
        elif t == "cv_contact_bias":
            inner = mm.CustomBondForce(f"1/(1+(r/{p['r0']!r})^{p['p']})")
            for a in p["group_a"]["indices"]:
                for b in p["group_b"]["indices"]:
                    inner.addBond(a, b, [])
            inner.setUsesPeriodicBoundaryConditions(True)
            f = mm.CustomCVForce(f"0.5*{p['k']!r}*(C-{p['c0']!r})^2")
            f.addCollectiveVariable("C", inner)
        elif t == "cv_torsion_bias":
            at4, k, c0 = p["atoms"]["indices"], p["k"], p["at"]
            if p["func"] == "none":
                f = mm.CustomTorsionForce(f"0.5*{k!r}*dp^2; dp=theta-({c0!r})-6.283185307179586*"
                                          f"floor((theta-({c0!r})+3.141592653589793)/6.283185307179586)")
                f.addTorsion(*at4, [])
                f.setUsesPeriodicBoundaryConditions(True)
            else:
                inner = mm.CustomTorsionForce("theta")
                inner.addTorsion(*at4, [])
                inner.setUsesPeriodicBoundaryConditions(True)
                f = mm.CustomCVForce(f"0.5*{k!r}*({p['c']!r}*{p['func']}({p['n']}*(phi-({p['x0']!r})))-({c0!r}))^2")
                f.addCollectiveVariable("phi", inner)
        else:
            raise ValueError(t)
        f.setForceGroup(group)
        out.append(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--module", required=True)
    ap.add_argument("--case", required=True, choices=("tri", "rect", "deverr"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    name = f"{a.case}{('_' + a.tag) if a.tag else ''}"
    logf = open(os.path.join(a.out, f"{name}.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    import openmm as mm
    import openmm.unit as u
    from om_sampling.runtime.molink_force import molinkforce
    from kernelcraft.runtime import force_region

    mf = molinkforce()
    box = TRI if a.case == "tri" else np.diag(np.diag(TRI))  # deverr 用正交盒:ABI 13 模块也能跑,做负对照
    spec, masses, x0 = build(np.diag(TRI), box)  # 按本次的盒子平移整数个格矢
    n = len(x0)
    log(f"case {a.case} module {a.module}; atoms {n}, operators {len(spec['operators'])}; box {box.tolist()}")
    # deverr 用不融合计划:distance 是单算子发射,ints = [n, i, j, ...](kc_api.h CV_DISTANCE),改 j 即可
    region = force_region.export(copy.deepcopy(spec), fuse=a.case != "deverr", torsion_cse=a.case != "deverr")
    if a.case == "deverr":
        L = next(L for L in region["launches"] if L["op_name"] == "cv_distance_bias")
        log(f"corrupting launch {L['op_name']} ints {L['ints']}")
        L["ints"][2] = n + 5
    plan = os.path.join(a.out, f"plan_{name}.txt")
    force_region.write_module_plan(region, plan)

    def system(with_kc, with_native):
        s = mm.System()
        for mass in masses:
            s.addParticle(float(mass))
        s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        if with_kc:
            f = mf.MOLINKForce("abi.module")
            f.setModuleLibrary(a.module)
            f.setModuleConfig(json.dumps({"plan_file": plan}))
            f.setForceGroup(1)
            s.addForce(f)
        if with_native:
            for f in native_forces(spec, mm, 2):
                s.addForce(f)
        return s

    plat = mm.Platform.getPlatformByName("CUDA")

    def ctx(s, precision, velocities=True):
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.001 * u.picoseconds)
        integ.setRandomNumberSeed(20261209)
        c = mm.Context(s, integ, plat, {"Precision": precision})
        c.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        c.setPositions(x0 * u.nanometer)
        if velocities:  # setVelocitiesToTemperature 会触发一次力评估
            c.setVelocitiesToTemperature(300 * u.kelvin, 20261209)
        return c

    def ef(c, group):
        st = c.getState(getEnergy=True, getForces=True, groups={group})
        return (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                np.array(st.getForces().value_in_unit(u.kilojoule_per_mole / u.nanometer)))

    if a.case == "deverr":
        lib = ctypes.CDLL(os.path.abspath(a.module))
        chk = getattr(lib, "molink_kc_check_device_error", None)
        if chk is not None:
            chk.argtypes, chk.restype = [ctypes.c_char_p, ctypes.c_size_t], ctypes.c_int
        from molink.runtime import commit_checks
        force_region.register_commit_check(a.module)
        c = ctx(system(True, True), "mixed", velocities=False)
        e_ref, _ = ef(c, 2)
        for k in range(1, 4):
            try:
                e1, f1 = ef(c, 1)
                log(f"evaluation {k}: OK, E_kc {e1:.10g} (native, all terms {e_ref:.10g}; diff {e1 - e_ref:.6g})")
            except Exception as ex:  # noqa: BLE001
                log(f"evaluation {k}: raised {type(ex).__name__}: {ex}")
            if k == 1:
                if chk is None:
                    log("module has no molink_kc_check_device_error")
                else:
                    buf = ctypes.create_string_buffer(1024)
                    r = chk(buf, len(buf))
                    log(f"molink_kc_check_device_error -> {r}: {buf.value.decode()}")
                try:
                    commit_checks.run()
                    log("commit_checks.run(): passed (would commit)")
                except Exception as ex:  # noqa: BLE001
                    log(f"commit_checks.run(): raised {type(ex).__name__}: {ex}")
        return

    c_mix = ctx(system(True, True), "mixed")
    c_dbl = ctx(system(False, True), "double")
    ok_all = True

    def compare(label):
        nonlocal ok_all
        st = c_mix.getState(getPositions=True)
        xq = st.getPositions(asNumpy=True)
        bv = st.getPeriodicBoxVectors()
        c_dbl.setPeriodicBoxVectors(*bv)
        c_dbl.setPositions(xq)
        e1, f1 = ef(c_mix, 1)
        e2m, f2m = ef(c_mix, 2)
        e2d, f2d = ef(c_dbl, 2)
        noise_f = max(float(np.abs(f2m - f2d).max()), 1e-9)
        de, df = abs(e1 - e2d), float(np.abs(f1 - f2d).max())
        xa = np.asarray(xq.value_in_unit(u.nanometer))
        bound_e = np.sqrt(3.0) * 2.0 ** -24 * float(np.abs(xa).max()) * float(np.linalg.norm(f2d, axis=1).sum())
        ok = de <= bound_e and df <= 2 * noise_f
        ok_all = ok_all and ok
        log(f"{label}: E kc {e1:.12g} ref {e2d:.12g} |dE| {de:.3g} (bound {bound_e:.3g}, ratio {de / bound_e:.3f}; "
            f"mixed-double {abs(e2m - e2d):.3g}); max|dF| {df:.3g} (noise {noise_f:.3g}, ratio {df / noise_f:.2f}); "
            f"max|F| {np.abs(f2d).max():.3g} -> {'PASS' if ok else 'FAIL'}")
        return e1, f1

    try:
        e1, f1 = compare("initial")
    except Exception as ex:  # noqa: BLE001
        log(f"initial evaluation raised {type(ex).__name__}: {ex}")
        return
    if a.case == "rect":
        np.savez(os.path.join(a.out, f"{name}_group1.npz"), e=e1, f=f1)
    c_mix.getIntegrator().step(200)
    compare("after 200 Langevin steps")
    if a.case == "tri":
        c_mix.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in TRI2])
        compare(f"after setPeriodicBoxVectors {TRI2.tolist()}")
    log(f"OVERALL {'PASS' if ok_all else 'FAIL'}")


if __name__ == "__main__":
    main()
