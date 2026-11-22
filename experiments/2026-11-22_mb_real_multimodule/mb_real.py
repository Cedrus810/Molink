"""M-B 真实多模块冒烟(2026-11-22;docs/MULTI_MODULE_FORCE_DESIGN.md §4 A2 / A3 / A5;INDEX §6.2)。

用户 2026-11-22:"你可以动m-b了还是咋说 可以动了吧"。openmm-ES 窗口说目前能凑出的真实多模块只有
"KERNELCRAFT 模块 + ost_geom_bias 挂在同一个 Force 上"。

体系:DHFR(openmmtools JAC;PME 0.9 nm、HBonds)。同一个 Context 里三个 MOLINKForce:
  group 1  一个 Force、两个模块:模块 0 = libkernelcraft_module.so(8 distance + 8 contact,fused 计划,同 M-D 第一段),
           模块 1 = openmm-ES 的 ost_geom_bias(默认 build/molink,0.8.10),配置、全局参数、邻居表从 group 3 的 Force 原样拷来
  group 2  只挂 KERNELCRAFT 模块的 Force(同一计划、同名全局参数)
  group 3  openmm-ES PathAMolink 建的 ost_geom_bias Force:复杂负载的 CV 组(hydration、q6 全部水氧、PATHMSD s/z、
           4 个 coordination、三层 combine),harmonic 静态偏置,hydration / q6 开邻居表
判据(A2):group 1 与 group {2,3} 的力逐位相同;能量差 ≤ 2 个末位(K = 2,double 的 ulp 按 |E| 取)。
  KERNELCRAFT 内部用 double atomicAdd,同一输入重复算可能差末位(交接 11-20 §4),所以同时报告 group {2,3} 自身重复算的差,
  只作读数,不改判据。
情形:初始;Langevin 200 步;setParameter(KERNELCRAFT 的 kd0 与 ost_geom_bias 的一个 kappa,A3 / A5:下一次力评估生效);
      读 checkpoint;再 100 步。精度 mixed 与 double 各一个 Context。
冒烟,不可续跑。用法见 run_180.sh。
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


def dhfr_cv_config(prm, pos, n_coord):
    """复杂负载(openmm-ES experiments/2026-11-20_cvgraph/complex_workload.py build_config)的 CV 组,去掉 MetaD。"""
    atoms = list(prm.topology.atoms())
    water_o = [a.index for a in atoms if a.residue.name in ("WAT", "HOH") and a.element.symbol == "O"]
    heavy = lambda lo, hi: [a.index for a in atoms if lo <= a.residue.index < hi and a.element.symbol != "H"
                            and a.residue.name not in ("WAT", "HOH")]
    solute = heavy(20, 60)[:256]
    ca = [a.index for a in atoms if a.residue.index < 80 and a.name == "CA"]
    x0 = pos[ca]
    ax = np.array([1.0, 0.5, -0.3]) / np.linalg.norm([1.0, 0.5, -0.3])
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    R = np.eye(3) + np.sin(0.35) * K + (1 - np.cos(0.35)) * K @ K
    x1 = (x0 - x0.mean(0)) @ R.T + x0.mean(0) + 0.3
    frames = [((1 - t) * x0 + t * x1).tolist() for t in np.linspace(0.0, 1.0, 20)]
    sw = {"r0": 0.30, "nn": 6, "cutoff_start": 0.35, "cutoff": 0.42}
    pocket = heavy(90, 96)
    cvs = [{"name": "hyd", "kind": "hydration", "atoms": [water_o, solute], "r_on": 0.325, "r_off": 0.375},
           dict({"name": "q6w", "kind": "q6", "atoms": [water_o]}, **sw),
           {"name": "ps", "kind": "pathmsd", "atoms": ca, "frames": frames, "lambda": 50.0, "component": "s"},
           {"name": "pz", "kind": "pathmsd", "atoms": ca, "frames": frames, "lambda": 50.0, "component": "z"}]
    cvs += [{"name": f"co{k}", "kind": "coordination", "atoms": [heavy(60 + k, 64 + k), pocket], "r0": 0.45, "nn": 6}
            for k in range(n_coord)]
    cvs += [{"name": "c1", "kind": "combine", "args": ["ps", "hyd"], "coefficients": [1.0, 0.1]},
            {"name": "c2", "kind": "combine", "args": ["c1"] + [f"co{k}" for k in range(min(4, n_coord))],
             "coefficients": [1.0] + [0.2] * min(4, n_coord)},
            {"name": "c3", "kind": "combine", "args": ["c2", "q6w"], "coefficients": [1.0, 5.0]}]
    names = [c["name"] for c in cvs]
    biases = [{"name": "h", "kind": "harmonic", "cvs": names, "kappa": [0.01] * len(names), "at": [0.0] * len(names)}]
    return cvs, biases, {"water_o": len(water_o), "solute": len(solute), "ca": len(ca), "n_cv": len(cvs)}


def kc_spec(prm, pos, box, n, nd, nc):
    """M-D 第一段 openmm_seam.py 的 KERNELCRAFT 力区域 spec(nd distance + nc contact)。"""
    res = list(prm.topology.residues())
    ca = [x.index for r in res for x in r.atoms() if x.name == "CA"]
    heavy = lambda r: [x.index for x in res[r].atoms() if x.element is not None and x.element.symbol != "H"]
    ops, gmap = [], {}
    for c in range(nd):
        i, j = ca[3 * c], ca[3 * c + 12]
        d0 = float(np.linalg.norm(pos[i] - pos[j])) + 0.1
        ops.append({"name": f"cvd{c}", "type": "cv_distance_bias", "kind": "force_provider",
                    "params": {"i": i, "j": j, "k": 50.0 + c, "d0": d0},
                    "inputs": [{"buffer": "positions", "epoch": "t"}],
                    "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]})
        gmap[f"cvd{c}.k"] = f"kd{c}"
    for c in range(nc):
        ops.append({"name": f"cvc{c}", "type": "cv_contact_bias", "kind": "force_provider",
                    "params": {"group_a": {"indices": heavy(10 + 4 * c)}, "group_b": {"indices": heavy(13 + 4 * c)},
                               "r0": 0.5, "p": 6, "k": 2.0 + c, "c0": 1.0},
                    "inputs": [{"buffer": "positions", "epoch": "t"}],
                    "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]})
        gmap[f"cvc{c}.k"] = f"kc{c}"
    spec = {
        "schema_version": "0", "run_identity": {"run_id": "mb-real-dhfr"},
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
    return spec, gmap


def copy_module(src, dst):
    """把单模块 Force src 的模块 0(库、配置、全局参数、每粒子参数、表、邻居表)作为新模块加到 dst;返回模块下标。"""
    m = dst.addModule(src.getModuleLibrary(0), src.getModuleConfig(0))
    for i in range(src.getNumGlobalParameters(0)):
        dst.addGlobalParameter(src.getGlobalParameterName(i, 0), src.getGlobalParameterDefaultValue(i, 0), m)
    for i in range(src.getNumPerParticleParameters(0)):
        dst.addPerParticleParameter(src.getPerParticleParameterName(i, 0), m)
    for i in range(src.getNumParticles(0)):
        dst.addParticle(list(src.getParticleParameters(i, 0)), m)
    for i in range(src.getNumTables(0)):
        t = dst.addTable(src.getTableName(i, 0), list(src.getTableShape(i, 0)), m)
        dst.setTableValues(t, list(src.getTableValues(i, 0)), m)
    for i in range(src.getNumNeighborLists(0)):
        t = dst.addNeighborList(src.getNeighborListName(i, 0), list(src.getNeighborListGroupA(i, 0)),
                                list(src.getNeighborListGroupB(i, 0)), src.getNeighborListCutoff(i, 0), m)
        cap = src.getNeighborListInitialCapacity(i, 0)
        if cap:
            dst.setNeighborListInitialCapacity(t, cap, m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--kc-module", required=True)
    ap.add_argument("--nd", type=int, default=8)
    ap.add_argument("--nc", type=int, default=8)
    ap.add_argument("--n-coord", type=int, default=4)
    ap.add_argument("--precisions", default="mixed,double")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "mb_real.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    for p in (os.path.join(OMES, "src"), MOLINK, os.path.join(MOLINK, "compiler")):
        sys.path.insert(0, p)
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    import openmmtools
    from om_sampling.spec import config_from_dict
    from om_sampling.runtime.molink_force import PathAMolink, molinkforce, module_library
    from kernelcraft.runtime import force_region
    mf = molinkforce()
    log(f"molinkforce {mf.__file__}; ost_geom_bias {module_library('ost_geom_bias')}; kernelcraft {a.kc_module}")

    data = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
    prm = app.AmberPrmtopFile(os.path.join(data, "JAC.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(data, "JAC.inpcrd"))
    pos = np.array(crd.positions.value_in_unit(u.nanometer))
    bv = crd.boxVectors.value_in_unit(u.nanometer)
    box = np.array([bv[0].x, bv[1].y, bv[2].z])
    n = len(pos)

    cvs, biases, counts = dhfr_cv_config(prm, pos, a.n_coord)
    cfg = config_from_dict({"system": {"loader": "amber", "prmtop": os.path.join(data, "JAC.prmtop"),
                                       "crd": os.path.join(data, "JAC.inpcrd")},
                            "cvs": cvs, "biases": biases, "run": {}})
    log(f"geom CVs {counts}")

    spec, gmap = kc_spec(prm, pos, box, n, a.nd, a.nc)
    t = time.time()
    r = force_region.export(copy.deepcopy(spec), fuse=True, globals_map=gmap)
    plan = os.path.join(a.out, "plan_fused.txt")
    force_region.write_module_plan(r, plan)
    kc_globals = [(g, next(q["default"] for q in r["params"] if q["global"] == k)) for k, g in enumerate(r["globals"])]
    log(f"kernelcraft export: {time.time() - t:.2f} s, launches {len(r['launches'])}, globals {len(kc_globals)}")

    def kc_force(group):
        f = mf.MOLINKForce("abi.module")
        f.setModuleLibrary(a.kc_module)
        f.setModuleConfig(json.dumps({"plan_file": plan}))
        for g, d in kc_globals:
            f.addGlobalParameter(g, d)
        f.setForceGroup(group)
        return f

    def build_system():
        s = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
        geom = PathAMolink(cfg.cvs, cfg.biases, s, prm.topology, force_group=3, readout_device="cpu",
                           hydration_neighbor_list=True, steinhardt_neighbor_list=True)
        merged = kc_force(1)
        m = copy_module(geom.force, merged)
        s.addForce(merged)
        s.addForce(kc_force(2))
        info = {"modules": merged.getNumModules(), "geom_module_index": m,
                "geom_globals": [geom.force.getGlobalParameterName(i) for i in range(geom.force.getNumGlobalParameters())],
                "geom_lists": geom.force.getNumNeighborLists(), "geom_tables": geom.force.getNumTables()}
        return s, geom, info

    plat = mm.Platform.getPlatformByName("CUDA")
    ok_all = True
    for prec in a.precisions.split(","):
        t = time.time()
        s, geom, info = build_system()
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261122)
        c = mm.Context(s, integ, plat, {"Precision": prec})
        c.setPeriodicBoxVectors(*bv)
        c.setPositions(pos * u.nanometer)
        log(f"[{prec}] Context built in {time.time() - t:.1f} s; merged Force {info['modules']} modules, geom "
            f"{len(info['geom_globals'])} globals, {info['geom_lists']} neighbor lists, {info['geom_tables']} tables")

        def ef(groups):
            st = c.getState(getEnergy=True, getForces=True, groups=set(groups))
            return (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                    np.array(st.getForces().value_in_unit(u.kilojoule_per_mole / u.nanometer)))

        def compare(label):
            nonlocal ok_all
            e1, f1 = ef({1})
            e23, f23 = ef({2, 3})
            e23b, f23b = ef({2, 3})
            e2, _ = ef({2})
            e3, _ = ef({3})
            ulp = np.spacing(max(abs(e1), abs(e23)))
            de = abs(e1 - e23)
            nd_f = int(np.count_nonzero(f1 != f23))
            df = float(np.abs(f1 - f23).max())
            rep_e, rep_f = abs(e23 - e23b), int(np.count_nonzero(f23 != f23b))
            ok = nd_f == 0 and de <= 2 * ulp
            ok_all = ok_all and ok
            log(f"[{prec}] {label}: E merged {e1:.12g} separate {e23:.12g} (kc {e2:.10g} + geom {e3:.10g}); "
                f"|dE| {de:.3g} = {de / ulp:.1f} ulp; force components differing {nd_f}/{f1.size}, max|dF| {df:.3g}, "
                f"max|F| {np.abs(f23).max():.3g}; separate repeat: |dE| {rep_e:.3g}, {rep_f} components differ "
                f"-> {'PASS' if ok else 'FAIL'}")
            return e1, e2, e3

        compare("initial")
        integ.step(200)
        e1, e2, e3 = compare("after 200 Langevin steps")
        gk = info["geom_globals"][0]
        c.setParameter("kd0", 3.0 * c.getParameter("kd0"))
        c.setParameter(gk, 4.0 * c.getParameter(gk))
        e1b, e2b, e3b = compare(f"after setParameter(kd0 x3, {gk} x4)")
        changed = e2b != e2 and e3b != e3 and e1b != e1
        ok_all = ok_all and changed
        log(f"[{prec}] setParameter takes effect on the next evaluation (kc {e2:.10g}->{e2b:.10g}, geom "
            f"{e3:.10g}->{e3b:.10g}, merged {e1:.10g}->{e1b:.10g}) {'PASS' if changed else 'FAIL'}")
        ck = c.createCheckpoint()
        integ.step(50)
        c.loadCheckpoint(ck)
        compare("after loadCheckpoint")
        integ.step(100)
        compare("100 more steps")
        del c, integ, s, geom
    log("ALL PASS" if ok_all else "SOME FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
