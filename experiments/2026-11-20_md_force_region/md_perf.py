"""M-D 第一段第 3 步:计时(docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md §4;用户 2026-11-20 "你跑起来")。

同一个 OpenMM Context 里 CV 偏置区域的附加成本,三种做法:
  kcu_K  KERNELCRAFT 不融合计划,经 abi.module(libkernelcraft_module.so)
  kcf_K  KERNELCRAFT 融合计划,同上
  omm_K  OpenMM 原生:distance = CustomBondForce,contact = CustomCVForce(CustomBondForce 对 A×B)
  base   不加 CV
K ∈ --K(每个 K:K/2 个 distance + K/2 个 contact,选法同 openmm_seam.py)。
体系:DHFR(openmmtools JAC;PME 0.9 nm、HBonds、LangevinMiddle 300 K / 1 ps^-1 / 2 fs),CUDA mixed。
方法同 experiments/2026-11-20_mb_step0_kforce/kforce_perf.py:每轮打乱顺序各跑一次,积分 --steps 步,墙钟以
getState(getVelocities) 括住;与 base 配对求差,bootstrap 95% 区间。
另记:导出(Python 编译)时间、建 Context 时间、第一次力评估时间(完整作业成本,CODE_GAPS MOL-1)。
计时前核对:kc*_K 与 omm_K 的 group 1 能量之差 ≤ 2 × 一阶舍入上界 √3·2⁻²⁴·max|x|·Σ‖F_i‖
(两边都用 float 坐标;第 2 步用户同意的判据,两侧各一份)。
不可续跑(短跑,从头重跑)。
"""
import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--module", required=True)
    ap.add_argument("--K", type=int, nargs="+", default=[2, 8, 32])
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=500)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "md_perf.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    t_import = time.time()
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    import openmmtools
    import molinkforce
    sys.path.insert(0, "/home/ruigengji/molink/compiler")
    from kernelcraft.runtime import force_region
    t_import = time.time() - t_import

    loaded = mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
    assert any("OpenMMMOLINKCuda" in n for n in loaded), loaded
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
    log(f"START DHFR {n} atoms; host {os.uname().nodename}; openmm {mm.__version__}; K {a.K}; "
        f"rounds {a.rounds} x {a.steps} steps, warmup {a.warmup}; imports {t_import:.1f} s")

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
                p = {"i": x1, "j": x2, "k": k, "d0": ref0}
                t = "cv_distance_bias"
            else:
                p = {"group_a": {"indices": x1}, "group_b": {"indices": x2}, "r0": 0.5, "p": 6, "k": k, "c0": ref0}
                t = "cv_contact_bias"
            ops.append({"name": name, "type": t, "kind": "force_provider", "params": p,
                        "inputs": [{"buffer": "positions", "epoch": "t"}],
                        "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]})
            gmap[f"{name}.k"] = g
        spec = {
            "schema_version": "0", "run_identity": {"run_id": f"md-perf-K{K}"},
            "system": {"n_particles": n, "pbc": True, "box": box.tolist(),
                       "topology": {"bonds": [], "exclusions": "1-2"},
                       "masses": {"file": "masses.npy"}, "initial_state": {"file": "state_step0.npz"}},
            "contract": {"units": {"length": "nm", "energy": "kJ/mol", "time": "ps"},
                         "precision": {"policy": "float64"}, "operators_declared": [o["name"] for o in ops]},
            "operators": ops, "integrator": {"type": "velocity_verlet", "dt_ps": 0.002},
            "execution": {"trace": {k: False for k in ("dot", "json_ir", "timeline", "buffer_lifetimes",
                                                       "write_counts")},
                          "determinism_level": "run_to_run"},
            "validation": {"oracle": ["cpu_fp64"], "nve_steps": 1,
                           "tolerance_policy": {"path": "tolerance/kernelcraft-v0/base.json", "version": "0.1.0"},
                           "compare_intermediates": True},
        }
        return spec, gmap

    meta = {"import_s": t_import, "export_s": {}, "context_s": {}, "first_eval_s": {}, "plans": {}}

    def kc_force(K, fuse):
        spec, gmap = spec_of(K)
        t = time.time()
        r = force_region.export(copy.deepcopy(spec), fuse=fuse, globals_map=gmap)
        path = os.path.join(a.out, f"plan_K{K}_{'fused' if fuse else 'unfused'}.txt")
        force_region.write_module_plan(r, path)
        name = f"{'kcf' if fuse else 'kcu'}_{K}"
        meta["export_s"][name] = time.time() - t
        meta["plans"][name] = {"launches": len(r["launches"]), "kernels": r["explain"]["kernels_per_region"],
                               "fusion": r["explain"]["fusion"]}
        f = molinkforce.MOLINKForce("abi.module")
        f.setModuleLibrary(a.module)
        f.setModuleConfig(json.dumps({"plan_file": path}))
        for k, g in enumerate(r["globals"]):
            f.addGlobalParameter(g, next(q["default"] for q in r["params"] if q["global"] == k))
        f.setForceGroup(1)
        return [f]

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

    names = ["base"] + [f"{k}_{K}" for K in a.K for k in ("kcu", "kcf", "omm")]
    ctxs = {}
    for nme in names:
        system = make_system()
        if nme != "base":
            kind, K = nme.split("_")[0], int(nme.split("_")[1])
            for f in (omm_forces(K) if kind == "omm" else kc_force(K, kind == "kcf")):
                system.addForce(f)
        t = time.time()
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261120)
        ctx = mm.Context(system, integ, plat, {"Precision": "mixed"})
        ctx.setPeriodicBoxVectors(*bv)
        ctx.setPositions(minimized)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 20261120)
        meta["context_s"][nme] = time.time() - t
        t = time.time()
        ctx.getState(getEnergy=True, getForces=True)
        meta["first_eval_s"][nme] = time.time() - t
        ctxs[nme] = ctx
        log(f"built {nme}: Context {meta['context_s'][nme]:.2f} s, first evaluation {meta['first_eval_s'][nme]:.3f} s"
            + (f", export {meta['export_s'][nme]:.2f} s, launches {meta['plans'][nme]['launches']}, "
               f"kernels {meta['plans'][nme]['kernels']}" if nme in meta["export_s"] else ""))

    ok = True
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
            log(f"check K={K} {kind} vs omm: group-1 energy {e:.10g} / {eo:.10g}, |dE| {abs(e - eo):.3g} "
                f"(2 x bound {2 * bound:.3g}) {'OK' if good else 'DIFFERENT'}")
    if not ok:
        raise SystemExit("KERNELCRAFT and OpenMM-native energies differ before timing")

    for nme in names:
        ctxs[nme].getIntegrator().step(a.warmup)
        ctxs[nme].getState(getVelocities=True)
    log("warmup done")
    rng = random.Random(20261120)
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
    boot = np.random.default_rng(20261120)
    summary = {}
    refv = np.array(ms["base"])
    for nme in names:
        v = np.array(ms[nme])
        d = v - refv
        bs = [boot.choice(d, len(d)).mean() for _ in range(2000)]
        summary[nme] = {"median_ms": float(np.median(v)),
                        "vs_base_ms": [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        log(f"{nme:10s} median {np.median(v):.4f} ms/step  vs base {d.mean():+.4f} "
            f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] ms")
    json.dump({"args": vars(a), "ms": ms, "summary": summary, "meta": meta},
              open(os.path.join(a.out, "md_perf.json"), "w"), indent=1)
    log("DONE")


if __name__ == "__main__":
    main()
