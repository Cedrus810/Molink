"""D4 实测验证(180;用户 2026-11-22:"啊验证对错是 180 不是fulda啊"、"那就直接做")。

同一个 DHFR OpenMM Context 族里(PME 0.9 nm、HBonds、LangevinMiddle 2 fs,CUDA mixed),每步附加成本(与 base 配对):
  kc0      空力区域计划(只有 force_zero + energy_reduce)经 abi.module:用来实测本机的模块固定开销
           module_overhead = (kc0 − base) − region_fixed(N)(gather / scatter / float↔double 转换 / 发射开销)
  kcu_K    KERNELCRAFT 不融合计划(K/2 distance + K/2 contact,选法同 M-D 第一段 md_perf.py)
  kcf_K    KERNELCRAFT 融合计划(cost.select 用本机标定)
  omm_K    OpenMM 原生 CustomBondForce / CustomCVForce
K = 2 / 8 / 32。
检验:(1) KERNELCRAFT 两种计划的预测(predict_region + region_fixed + module_overhead)与实测比对(同一个量:每步附加 µs);
      K = 0 用来定 module_overhead,K = 2/8/32 是真预测;
      (2) choose_backend(备选 omm 用实测值)选中的,是否就是三者里实测最快的。
标定:calib_cache.load_or_calibrate(本机缓存,180 的 d6_cache)。
计时前核对 kc vs omm 的 group-1 能量(一阶舍入上界的 2 倍,同 md_perf.py)。冒烟级,不可续跑。
用法:python d4_verify.py --out DIR --module SO --calib-dir DIR [--rounds 10 --steps 2000 --warmup 500]
"""
import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, "/home/ruigengji/molink/compiler")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--module", required=True)
    ap.add_argument("--calib-dir", required=True)
    ap.add_argument("--K", type=int, nargs="+", default=[2, 8, 32])
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=500)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "d4_verify.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    import openmmtools
    import molinkforce
    from kernelcraft.analysis import calib_cache, cost, fusion
    from kernelcraft.analysis.build import build_step_ir
    from kernelcraft.backends.cuda import binding_table as bt
    from kernelcraft.runtime import force_region, region_bench

    lib = bt.load()
    consts, cinfo = calib_cache.load_or_calibrate(lib, a.calib_dir, log=log)
    model = cost.Model(consts)

    loaded = mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
    assert any("OpenMMMOLINKCuda" in x for x in loaded), loaded
    data = os.path.join(os.path.dirname(openmmtools.__file__), "data")
    prm = app.AmberPrmtopFile(os.path.join(data, "dhfr", "JAC.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(data, "dhfr", "JAC.inpcrd"))
    pos = np.array(crd.positions.value_in_unit(u.nanometer))
    bv = crd.boxVectors.value_in_unit(u.nanometer)
    box = np.array([bv[0].x, bv[1].y, bv[2].z])
    n = len(pos)
    res = list(prm.topology.residues())
    ca = [x.index for r in res for x in r.atoms() if x.name == "CA"]
    heavy = lambda r: [x.index for x in res[r].atoms() if x.element is not None and x.element.symbol != "H"]
    make_system = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                                           constraints=app.HBonds)
    plat = mm.Platform.getPlatformByName("CUDA")
    log(f"START DHFR {n} atoms; host {os.uname().nodename}; calib {cinfo['action']} {cinfo['path']}; K {a.K}; "
        f"rounds {a.rounds} x {a.steps} steps")

    def cvs(K):
        nd, nc = K // 2, K - K // 2
        out = []
        for c in range(nd):
            i, j = ca[3 * c], ca[3 * c + 12]
            out.append(("d", f"cvd{c}", i, j, 50.0 + c, float(np.linalg.norm(pos[i] - pos[j])) + 0.1, f"kd{c}"))
        for c in range(nc):
            out.append(("c", f"cvc{c}", heavy(10 + 4 * c), heavy(13 + 4 * c), 2.0 + c, 1.0, f"kc{c}"))
        return out

    def spec_of(K):
        ops, gmap = [], {}
        for kind, name, x1, x2, k, ref0, g in cvs(K):
            if kind == "d":
                p, t = {"i": x1, "j": x2, "k": k, "d0": ref0}, "cv_distance_bias"
            else:
                p = {"group_a": {"indices": x1}, "group_b": {"indices": x2}, "r0": 0.5, "p": 6, "k": k, "c0": ref0}
                t = "cv_contact_bias"
            ops.append({"name": name, "type": t, "kind": "force_provider", "params": p,
                        "inputs": [{"buffer": "positions", "epoch": "t"}],
                        "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]})
            gmap[f"{name}.k"] = g
        spec = {
            "schema_version": "0", "run_identity": {"run_id": f"d4-verify-K{K}"},
            "system": {"n_particles": n, "pbc": True, "box": box.tolist(),
                       "topology": {"bonds": [], "exclusions": "1-2"},
                       "masses": {"file": "masses.npy"}, "initial_state": {"file": "state_step0.npz"}},
            "contract": {"units": {"length": "nm", "energy": "kJ/mol", "time": "ps"},
                         "precision": {"policy": "float64"}, "operators_declared": [o["name"] for o in ops]},
            "operators": ops, "integrator": {"type": "velocity_verlet", "dt_ps": 0.002},
            "execution": {"trace": {k: False for k in ("dot", "json_ir", "timeline", "buffer_lifetimes",
                                                       "write_counts")}, "determinism_level": "run_to_run"},
            "validation": {"oracle": ["cpu_fp64"], "nve_steps": 1,
                           "tolerance_policy": {"path": "tolerance/kernelcraft-v0/base.json", "version": "0.1.0"},
                           "compare_intermediates": True},
        }
        return spec, gmap

    pred = {}

    def module_force(region, path):
        force_region.write_module_plan(region, path)
        f = molinkforce.MOLINKForce("abi.module")
        f.setModuleLibrary(a.module)
        f.setModuleConfig(json.dumps({"plan_file": path}))
        for k, g in enumerate(region["globals"]):
            f.addGlobalParameter(g, next(q["default"] for q in region["params"] if q["global"] == k))
        f.setForceGroup(1)
        return [f]

    def kc_forces(K, fuse):
        spec, gmap = spec_of(K)
        r = force_region.export(copy.deepcopy(spec), fuse=fuse, cost_consts=consts if fuse else None, globals_map=gmap)
        ir = build_step_ir(copy.deepcopy(spec))
        fp = cost.select(ir, fusion.propose(ir), model) if fuse else None
        pred[f"{'kcf' if fuse else 'kcu'}_{K}"] = {"region_us": cost.predict_region(model, ir, fp),
                                                    "launches": len(r["launches"]),
                                                    "kernels": r["explain"]["kernels_per_region"]}
        return module_force(r, os.path.join(a.out, f"plan_K{K}_{'fused' if fuse else 'unfused'}.txt"))

    def omm_forces(K):
        out = []
        for kind, name, x1, x2, k, ref0, g in cvs(K):
            if kind == "d":
                b = mm.CustomBondForce(f"0.5*{g}*(r-{ref0!r})^2")
                b.addGlobalParameter(g, k)
                b.addBond(x1, x2, [])
                b.setUsesPeriodicBoundaryConditions(True)
                b.setForceGroup(1)
                out.append(b)
            else:
                inner = mm.CustomBondForce("1/(1+(r/0.5)^6)")
                for p in x1:
                    for q in x2:
                        if p != q:
                            inner.addBond(p, q, [])
                inner.setUsesPeriodicBoundaryConditions(True)
                cv = mm.CustomCVForce(f"0.5*{g}*(C-{ref0!r})^2")
                cv.addGlobalParameter(g, k)
                cv.addCollectiveVariable("C", inner)
                cv.setForceGroup(1)
                out.append(cv)
        return out

    c0 = mm.Context(make_system(), mm.VerletIntegrator(0.001), plat, {"Precision": "mixed"})
    c0.setPeriodicBoxVectors(*bv)
    c0.setPositions(pos * u.nanometer)
    mm.LocalEnergyMinimizer.minimize(c0, 10.0, 200)
    minimized = c0.getState(getPositions=True).getPositions()
    del c0

    names = ["base", "kc0"] + [f"{k}_{K}" for K in a.K for k in ("kcu", "kcf", "omm")]
    ctxs = {}
    for nme in names:
        system = make_system()
        if nme == "kc0":
            for f in module_force(region_bench.empty_region(n), os.path.join(a.out, "plan_empty.txt")):
                system.addForce(f)
        elif nme != "base":
            kind, K = nme.split("_")[0], int(nme.split("_")[1])
            for f in (omm_forces(K) if kind == "omm" else kc_forces(K, kind == "kcf")):
                system.addForce(f)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261122)
        ctx = mm.Context(system, integ, plat, {"Precision": "mixed"})
        ctx.setPeriodicBoxVectors(*bv)
        ctx.setPositions(minimized)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 20261122)
        ctx.getState(getEnergy=True, getForces=True)
        ctxs[nme] = ctx
    log("contexts built: " + ", ".join(names))

    ok = True
    e0 = ctxs["kc0"].getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    log(f"check kc0 group-1 energy = {e0!r} (empty region, expected 0)")
    ok = ok and e0 == 0.0
    for K in a.K:
        so = ctxs[f"omm_{K}"].getState(getEnergy=True, getForces=True, getPositions=True, groups={1})
        eo = so.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        fo = np.array(so.getForces().value_in_unit(u.kilojoule_per_mole / u.nanometer))
        xa = np.array(so.getPositions().value_in_unit(u.nanometer))
        bound = np.sqrt(3.0) * 2.0 ** -24 * float(np.abs(xa).max()) * float(np.linalg.norm(fo, axis=1).sum())
        for kind in ("kcu", "kcf"):
            e = ctxs[f"{kind}_{K}"].getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(
                u.kilojoule_per_mole)
            good = abs(e - eo) <= 2 * bound
            ok = ok and good
            log(f"check K={K} {kind} vs omm: {e:.10g} / {eo:.10g}, |dE| {abs(e - eo):.3g} (2 x bound {2 * bound:.3g}) "
                f"{'OK' if good else 'DIFFERENT'}")
    if not ok:
        raise SystemExit("energy check failed before timing")

    for nme in names:
        ctxs[nme].getIntegrator().step(a.warmup)
        ctxs[nme].getState(getVelocities=True)
    rng = random.Random(20261122)
    ms = {nme: [] for nme in names}
    for r in range(a.rounds):
        order = names[:]
        rng.shuffle(order)
        for nme in order:
            ctx = ctxs[nme]
            ctx.getState(getVelocities=True)
            t = time.perf_counter()
            ctx.getIntegrator().step(a.steps)
            ctx.getState(getVelocities=True)
            ms[nme].append(1e3 * (time.perf_counter() - t) / a.steps)
        log(f"round {r + 1}/{a.rounds}: " + ", ".join(f"{x} {ms[x][-1]:.4f}" for x in names))

    boot = np.random.default_rng(20261122)
    refv = np.array(ms["base"])
    add = {}
    for nme in names[1:]:
        d = (np.array(ms[nme]) - refv) * 1e3  # µs
        bs = [boot.choice(d, len(d)).mean() for _ in range(2000)]
        add[nme] = {"mean_us": float(d.mean()), "ci95_us": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    fixed = cost.region_fixed(consts, n)
    overhead = add["kc0"]["mean_us"] - fixed
    log(f"base median {np.median(refv) * 1e3:.1f} µs/step; kc0 +{add['kc0']['mean_us']:.1f} µs "
        f"[{add['kc0']['ci95_us'][0]:.1f}, {add['kc0']['ci95_us'][1]:.1f}]; region_fixed {fixed:.2f} → "
        f"module_overhead {overhead:.2f} µs")
    rows, agree = [], True
    for K in a.K:
        spec, _ = spec_of(K)
        ir = build_step_ir(copy.deepcopy(spec))
        sel = cost.select(ir, fusion.propose(ir), model)
        ch = cost.choose_backend(model, ir, sel, n, overhead, {"openmm_native": add[f"omm_{K}"]["mean_us"]})
        meas = {"kernelcraft:fused": add[f"kcf_{K}"]["mean_us"], "kernelcraft:unfused": add[f"kcu_{K}"]["mean_us"],
                "openmm_native": add[f"omm_{K}"]["mean_us"]}
        best = min(meas, key=meas.get)
        agree = agree and best == ch["chosen"]
        for kind, key in (("kcu", "kernelcraft:unfused"), ("kcf", "kernelcraft:fused")):
            p = ch["options_us"][key]
            m = add[f"{kind}_{K}"]
            rows.append({"K": K, "plan": kind, "predicted_us": p, "measured_us": m["mean_us"], "ci95_us": m["ci95_us"],
                         "rel_err": (p - m["mean_us"]) / m["mean_us"], **pred[f"{kind}_{K}"]})
            log(f"K={K:2d} {kind}: predicted {p:7.1f} µs, measured {m['mean_us']:7.1f} [{m['ci95_us'][0]:.1f}, "
                f"{m['ci95_us'][1]:.1f}] µs, rel_err {(p - m['mean_us']) / m['mean_us']:+.1%} "
                f"(launches {pred[f'{kind}_{K}']['launches']}, kernels {pred[f'{kind}_{K}']['kernels']})")
        log(f"K={K:2d} omm measured {meas['openmm_native']:.1f} µs; chosen {ch['chosen']} / measured fastest {best} "
            f"-> {'AGREE' if best == ch['chosen'] else 'DISAGREE'}")
        rows.append({"K": K, "plan": "choice", "chosen": ch["chosen"], "measured_fastest": best,
                     "options_us": ch["options_us"], "measured_us": meas})
    json.dump({"args": vars(a), "ms": ms, "add_us": add, "region_fixed_us": fixed, "module_overhead_us": overhead,
               "rows": rows, "calib": cinfo}, open(os.path.join(a.out, "d4_verify.json"), "w"), indent=1,
              ensure_ascii=False)
    log("ALL AGREE" if agree else "SOME DISAGREE")


if __name__ == "__main__":
    main()
