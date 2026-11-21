"""M-D 第一段第 2 步(docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md §4):KERNELCRAFT 力区域计划经 abi.module 在真 OpenMM 里跑。

体系:DHFR(openmmtools JAC;PME 0.9 nm、HBonds;正交盒)。同一个 Context:
  group 1  MOLINKForce("abi.module") + libkernelcraft_module.so,计划 = runtime/force_region.export(...)
  group 2  同样的 CV 用 OpenMM 自己写:distance = CustomBondForce "0.5*k*(r-d0)^2";
           contact = CustomCVForce "0.5*k*(C-c0)^2",C = CustomBondForce "1/(1+(r/r0)^p)" 对 A×B(a≠b);都开 PBC
  两组的 k 都是同名 Context 全局参数(setParameter 同时改两组)。
判据(float 坐标噪声口径,同 JAX DPA4 第 3 步按最大值比,用户 2026-11-19 认可的做法):
  参照 = group 2 在 double 精度 Context 里的结果;噪声 = group 2 在 mixed 与 double 之间的差;
  力:max|dF| ≤ 2 × max|F_mixed − F_double| 判过。
  能量(用户 2026-11-20 同意,"可以"):float 坐标舍入的一阶上界 |dE| ≤ √3·δx·Σ_i‖F_i‖,δx = 2⁻²⁴·max|x|
  (模块拿到的坐标是 float,每个分量舍入 ≤ 2⁻²⁴|x|;F 取参照的 CV 偏置力)。
  (2026-11-20 第一版逐分量相除、第二版能量用单构型 mixed−double 差作噪声,都因噪声样本碰巧接近 0 误判,已改;见 RESULTS)
情形:初始;Langevin 200 步后(原子重排);setParameter 改 k(下一次力评估生效,并核对"晚一步"对照);
      读 checkpoint;fused 与 unfused 两种计划各跑一遍。
不可续跑(冒烟)。用法见 run_seam.sh。
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--nd", type=int, default=8)
    ap.add_argument("--nc", type=int, default=8)
    ap.add_argument("--module", required=True, help="libkernelcraft_module.so")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "seam.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    import openmmtools
    import molinkforce
    sys.path.insert(0, "/home/ruigengji/molink/compiler")
    from kernelcraft.runtime import force_region

    loaded = mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
    assert any("OpenMMMOLINKCuda" in n for n in loaded), loaded
    data = os.path.join(os.path.dirname(openmmtools.__file__), "data")
    prm = app.AmberPrmtopFile(os.path.join(data, "dhfr", "JAC.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(data, "dhfr", "JAC.inpcrd"))
    pos = np.array(crd.positions.value_in_unit(u.nanometer))
    bv = crd.boxVectors.value_in_unit(u.nanometer)
    box = np.array([bv[0].x, bv[1].y, bv[2].z])
    assert abs(bv[0].y) + abs(bv[0].z) + abs(bv[1].x) + abs(bv[1].z) + abs(bv[2].x) + abs(bv[2].y) == 0
    n = len(pos)
    res = list(prm.topology.residues())
    ca = [x.index for r in res for x in r.atoms() if x.name == "CA"]
    heavy = lambda r: [x.index for x in res[r].atoms() if x.element is not None and x.element.symbol != "H"]
    ops, globals_map, ref_cvs = [], {}, []
    for c in range(a.nd):
        i, j = ca[3 * c], ca[3 * c + 12]
        d0 = float(np.linalg.norm(pos[i] - pos[j])) + 0.1
        ops.append({"name": f"cvd{c}", "type": "cv_distance_bias", "kind": "force_provider",
                    "params": {"i": i, "j": j, "k": 50.0 + c, "d0": d0},
                    "inputs": [{"buffer": "positions", "epoch": "t"}],
                    "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]})
        globals_map[f"cvd{c}.k"] = f"kd{c}"
        ref_cvs.append(("d", i, j, 50.0 + c, d0, f"kd{c}"))
    for c in range(a.nc):
        ga, gb = heavy(10 + 4 * c), heavy(13 + 4 * c)
        ops.append({"name": f"cvc{c}", "type": "cv_contact_bias", "kind": "force_provider",
                    "params": {"group_a": {"indices": ga}, "group_b": {"indices": gb},
                               "r0": 0.5, "p": 6, "k": 2.0 + c, "c0": 1.0},
                    "inputs": [{"buffer": "positions", "epoch": "t"}],
                    "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]})
        globals_map[f"cvc{c}.k"] = f"kc{c}"
        ref_cvs.append(("c", ga, gb, 2.0 + c, 1.0, f"kc{c}"))
    spec = {
        "schema_version": "0", "run_identity": {"run_id": "md-seam-dhfr"},
        "system": {"n_particles": n, "pbc": True, "box": box.tolist(),
                   "topology": {"bonds": [], "exclusions": "1-2"},
                   "masses": {"file": "masses.npy"}, "initial_state": {"file": "state_step0.npz"}},
        "contract": {"units": {"length": "nm", "energy": "kJ/mol", "time": "ps"},
                     "precision": {"policy": "float64"}, "operators_declared": [o["name"] for o in ops]},
        "operators": ops, "integrator": {"type": "velocity_verlet", "dt_ps": 0.002},
        "execution": {"trace": {k: False for k in ("dot", "json_ir", "timeline", "buffer_lifetimes", "write_counts")},
                      "determinism_level": "run_to_run"},
        "validation": {"oracle": ["cpu_fp64"], "nve_steps": 1,
                       "tolerance_policy": {"path": "tolerance/kernelcraft-v0/base.json", "version": "0.1.0"},
                       "compare_intermediates": True},
    }
    plans = {}
    for fuse in (False, True):
        t = time.time()
        r = force_region.export(copy.deepcopy(spec), fuse=fuse, globals_map=globals_map)
        path = os.path.join(a.out, f"plan_{'fused' if fuse else 'unfused'}.txt")
        force_region.write_module_plan(r, path)
        json.dump(r["explain"], open(path.replace(".txt", ".explain.json"), "w"), indent=1)
        plans[fuse] = (path, r)
        log(f"export fuse={fuse}: {time.time() - t:.2f} s, launches {len(r['launches'])}, "
            f"kernels {r['explain']['kernels_per_region']}, globals {len(r['globals'])}")

    def system(plan_path, globals_list, with_ref):
        s = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
        if plan_path is not None:
            f = molinkforce.MOLINKForce("abi.module")
            f.setModuleLibrary(a.module)
            f.setModuleConfig(json.dumps({"plan_file": plan_path}))
            for gname, gdef in globals_list:
                f.addGlobalParameter(gname, gdef)
            f.setForceGroup(1)
            s.addForce(f)
        if with_ref:
            for kind, x1, x2, kdef, ref0, gname in ref_cvs:
                if kind == "d":
                    b = mm.CustomBondForce(f"0.5*{gname}*(r-{ref0!r})^2")
                    b.addGlobalParameter(gname, kdef)
                    b.addBond(x1, x2, [])
                    b.setUsesPeriodicBoundaryConditions(True)
                    b.setForceGroup(2)
                    s.addForce(b)
                else:
                    inner = mm.CustomBondForce("1/(1+(r/0.5)^6)")
                    for p in x1:
                        for q in x2:
                            if p != q:
                                inner.addBond(p, q, [])
                    inner.setUsesPeriodicBoundaryConditions(True)
                    cv = mm.CustomCVForce(f"0.5*{gname}*(C-{ref0!r})^2")
                    cv.addGlobalParameter(gname, kdef)
                    cv.addCollectiveVariable("C", inner)
                    cv.setForceGroup(2)
                    s.addForce(cv)
        return s

    plat = mm.Platform.getPlatformByName("CUDA")
    gl = [(g, next(q["default"] for q in plans[True][1]["params"] if q["global"] == k))
          for k, g in enumerate(plans[True][1]["globals"])]

    def ctx(system_, precision, positions):
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261120)
        c = mm.Context(system_, integ, plat, {"Precision": precision})
        c.setPeriodicBoxVectors(*bv)
        c.setPositions(positions)
        return c

    def ef(c, group):
        st = c.getState(getEnergy=True, getForces=True, groups={group})
        return (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                np.array(st.getForces().value_in_unit(u.kilojoule_per_mole / u.nanometer)))

    ok_all = True
    for fuse in (False, True):
        path = plans[fuse][0]
        tag = "fused" if fuse else "unfused"
        t = time.time()
        c_mix = ctx(system(path, gl, True), "mixed", pos * u.nanometer)
        log(f"[{tag}] mixed Context built in {time.time() - t:.1f} s")
        c_dbl = ctx(system(None, [], True), "double", pos * u.nanometer)

        def compare(label):
            nonlocal ok_all
            x = c_mix.getState(getPositions=True).getPositions(asNumpy=True)
            c_dbl.setPositions(x)
            for gname, _ in gl:
                c_dbl.setParameter(gname, c_mix.getParameter(gname))
            e1, f1 = ef(c_mix, 1)
            e2m, f2m = ef(c_mix, 2)
            e2d, f2d = ef(c_dbl, 2)
            noise_e = max(abs(e2m - e2d), 1e-9)
            noise_f = max(float(np.abs(f2m - f2d).max()), 1e-9)
            de, df = abs(e1 - e2d), float(np.abs(f1 - f2d).max())
            xa = np.asarray(x.value_in_unit(u.nanometer))
            bound_e = np.sqrt(3.0) * 2.0 ** -24 * float(np.abs(xa).max()) * float(np.linalg.norm(f2d, axis=1).sum())
            ok = de <= bound_e and df <= 2 * noise_f
            ok_all = ok_all and ok
            log(f"[{tag}] {label}: E kc {e1:.10g} ref {e2d:.10g} |dE| {de:.3g} (bound {bound_e:.3g}, ratio "
                f"{de / bound_e:.3f}; mixed-double {noise_e:.3g}); max|dF| {df:.3g} (noise {noise_f:.3g}, ratio "
                f"{df / noise_f:.2f}); max|F| {np.abs(f2d).max():.3g} -> {'PASS' if ok else 'FAIL'}")

        compare("initial")
        c_mix.getIntegrator().step(200)
        compare("after 200 Langevin steps")
        e_before = ef(c_mix, 1)[0]
        c_mix.setParameter("kd0", 3.0 * c_mix.getParameter("kd0"))
        if a.nc:
            c_mix.setParameter("kc0", 0.25 * c_mix.getParameter("kc0"))
        e_after = ef(c_mix, 1)[0]
        changed = e_after != e_before
        ok_all = ok_all and changed
        log(f"[{tag}] setParameter takes effect on the next evaluation: {e_before:.10g} -> {e_after:.10g} "
            f"{'PASS' if changed else 'FAIL'}")
        compare("after setParameter")
        ck = c_mix.createCheckpoint()
        c_mix.getIntegrator().step(50)
        c_mix.loadCheckpoint(ck)
        compare("after loadCheckpoint")
        c_mix.getIntegrator().step(100)
        compare("100 more steps")
        del c_mix, c_dbl
    log("ALL PASS" if ok_all else "SOME FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
