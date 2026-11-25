"""M-D 第二段示范:PTP1B C2 层的 20 个 CV(8 个二面角 + 12 个 cos / sin),KERNELCRAFT vs OpenMM 原生 vs ost_geom_bias(180)。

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

LAYER = os.path.join(OMES, "experiments/2026-11-22_ptp1b_cv/layer_C2.yaml")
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

    import yaml
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    from om_sampling.cv.selection import resolve
    from om_sampling.runtime.molink_force import PathAMolink, molinkforce
    from om_sampling.spec import config_from_dict
    from kernelcraft.analysis import calib_cache, cse
    from kernelcraft.analysis.build import build_step_ir
    from kernelcraft.backends.cuda import binding_table as bt
    from kernelcraft.runtime import force_region, openmm_bench, region_bench

    mf = molinkforce()
    lib = bt.load()
    consts, cinfo = calib_cache.load_or_calibrate(lib, a.calib_dir, log=log)

    # ---------------- CV 与偏置(openmm-ES 的解析)
    d = yaml.safe_load(open(LAYER))
    cfg_all = config_from_dict(d)
    pdb = app.PDBFile(d["system"]["pdb"])
    xml = open(d["system"]["system"]).read()
    make_system = lambda: mm.XmlSerializer.deserialize(xml)
    n = pdb.topology.getNumAtoms()
    cvs_all = resolve(cfg_all.cvs, pdb.topology, n)
    byname = {c.name: c for c in cvs_all}
    bias = cfg_all.biases[0]
    kap = dict(zip(bias.cvs, bias.parameters["kappa"]))
    cen = dict(zip(bias.cvs, bias.parameters["at"]))
    new = [c.name for c in cfg_all.cvs][2:2 + C2_NEW]
    rows = []  # (name, atoms4, func, n, x0, c, k, at)
    for nm in new:
        c = byname[nm]
        if c.kind == "torsion":
            rows.append((nm, tuple(int(i) for i in c.atoms), "none", 1, 0.0, 1.0, kap[nm], cen[nm]))
        else:
            p = c.parameters
            arg = byname[p["args"][0]]
            rows.append((nm, tuple(int(i) for i in arg.atoms), p["function"], int(p["multiplier"]),
                         float(p["offset"]), float(p["coefficient"]), kap[nm], cen[nm]))
    log(f"PTP1B C2: {len(rows)} CVs ({sum(r[2] == 'none' for r in rows)} torsions, "
        f"{sum(r[2] != 'none' for r in rows)} cos/sin); atoms {n}; calib {cinfo['action']} {cinfo['path']}")
    json.dump(rows, open(os.path.join(a.out, "cvs.json"), "w"), indent=1)

    # openmm-ES 配置:只含这 20 个 CV 与它们的偏置(给 PathAMolink)
    d_sub = copy.deepcopy(d)
    d_sub["cvs"] = [c for c in d["cvs"] if c["name"] in new]
    b0 = d_sub["biases"][0]
    keep = [i for i, nm in enumerate(b0["cvs"]) if nm in new]
    b0["cvs"] = [b0["cvs"][i] for i in keep]
    b0["kappa"] = [b0["kappa"][i] for i in keep]
    b0["at"] = [b0["at"][i] for i in keep]
    d_sub["biases"] = [b0]
    cfg = config_from_dict(d_sub)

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
    regions = {"kcf": force_region.export(copy.deepcopy(spec), fuse=True, cost_consts=consts),
               "kcu": force_region.export(copy.deepcopy(spec), fuse=False)}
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

    def ost_forces(group=None):
        """PathAMolink 在一个临时 System 上建 ost_geom_bias Force,再复制成一个新的 MOLINKForce(Force 不能同属两个 System)。"""
        tmp = make_system()
        geom = PathAMolink(cfg.cvs, cfg.biases, tmp, pdb.topology, readout_device="cpu")
        src = geom.force
        f = mf.MOLINKForce("abi.module")
        f.setModuleLibrary(src.getModuleLibrary(0))
        f.setModuleConfig(src.getModuleConfig(0))
        for i in range(src.getNumGlobalParameters(0)):
            f.addGlobalParameter(src.getGlobalParameterName(i, 0), src.getGlobalParameterDefaultValue(i, 0))
        assert src.getNumNeighborLists(0) == 0 and src.getNumTables(0) == 0
        if group is not None:
            f.setForceGroup(group)
        return [f]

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
    groups = {"kcf": 1, "kcu": 2, "omm": 3, "ost": 4}
    c_mix = context(kc_force("kcf", 1) + kc_force("kcu", 2) + omm_forces(3) + ost_forces(4))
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
        e4, f4 = ef(c_mix, 4)
        log(f"{label}: kcf vs ost directly: |dE| {abs(e1 - e4):.3g}, max|dF| {float(np.abs(f1 - f4).max()):.3g}")
    del c_mix, c_dbl
    log("CORRECTNESS " + ("ALL PASS" if ok_all else "SOME FAIL"))

    # ---------------- 计时
    builders = {"kcf": lambda: kc_force("kcf"), "kcu": lambda: kc_force("kcu"), "omm": omm_forces, "ost": ost_forces}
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

    # ---------------- decide:三方自选(OpenMM 里实测)
    harness = openmm_bench.OpenMMHarness(make_system, pdb.positions, box_vec, a.module, plan_dir=a.out)
    region, dec = region_bench.decide(lib, spec, consts, force_benchmark=True, harness=harness,
                                      alternative_forces={"openmm_native": omm_forces, "ost_geom_bias": ost_forces})
    log(f"decide: mode {dec['mode']}, chosen {dec['chosen']}, measured {dec['measured_us']}")
    if region is not None:
        for line in region["explain_lines"]:
            log("  " + line)
    json.dump({"add_us": add, "ms": ms, "cse": rep, "decide": dec, "correct": ok_all, "calib": cinfo},
              open(os.path.join(a.out, "ptp1b_c2.json"), "w"), indent=1, ensure_ascii=False, default=str)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
