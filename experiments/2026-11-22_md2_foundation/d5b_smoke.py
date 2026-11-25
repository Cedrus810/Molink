"""D5 补全冒烟(180):decide(force_benchmark=True, harness=OpenMMHarness, alternative_forces={"openmm_native": …}),
DHFR、K = 2 / 8 / 32(CV 选法同 d4_verify.py)。三个候选都在 OpenMM Context 里实测每步附加 µs,按实测选;
与 d4_verify 的长计时(d4v_20261122T054433:K=2 omm 23.9 / fused 27.1;K=8 fused 31.1 / omm 122.0;
K=32 fused 35.7 / omm 556.2)看选择是否一致。冒烟,不可续跑。用法:python d5b_smoke.py <outdir> <calib_dir> <module>
"""
import copy
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/home/ruigengji/molink/compiler")


def main():
    out, calib_dir, module = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    import openmmtools
    from kernelcraft.analysis import calib_cache
    from kernelcraft.backends.cuda import binding_table as bt
    from kernelcraft.runtime import openmm_bench, region_bench

    lib = bt.load()
    consts, _ = calib_cache.load_or_calibrate(lib, calib_dir)
    mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
    d = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
    prm = app.AmberPrmtopFile(os.path.join(d, "JAC.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(d, "JAC.inpcrd"))
    pos = np.array(crd.positions.value_in_unit(u.nanometer))
    bv = crd.boxVectors.value_in_unit(u.nanometer)
    n = len(pos)
    res = list(prm.topology.residues())
    ca = [x.index for r in res for x in r.atoms() if x.name == "CA"]
    heavy = lambda r: [x.index for x in res[r].atoms() if x.element is not None and x.element.symbol != "H"]
    make_system = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                                           constraints=app.HBonds)
    c0 = mm.Context(make_system(), mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"),
                    {"Precision": "mixed"})
    c0.setPeriodicBoxVectors(*crd.boxVectors)
    c0.setPositions(crd.positions)
    mm.LocalEnergyMinimizer.minimize(c0, 10.0, 200)
    minimized = c0.getState(getPositions=True).getPositions()
    del c0
    harness = openmm_bench.OpenMMHarness(make_system, minimized, crd.boxVectors, module, plan_dir=out)

    def cvs(K):
        nd, nc = K // 2, K - K // 2
        o = []
        for c in range(nd):
            i, j = ca[3 * c], ca[3 * c + 12]
            o.append(("d", f"cvd{c}", i, j, 50.0 + c, float(np.linalg.norm(pos[i] - pos[j])) + 0.1, f"kd{c}"))
        for c in range(nc):
            o.append(("c", f"cvc{c}", heavy(10 + 4 * c), heavy(13 + 4 * c), 2.0 + c, 1.0, f"kc{c}"))
        return o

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
        return {"schema_version": "0", "run_identity": {"run_id": f"d5b-K{K}"},
                "system": {"n_particles": n, "pbc": True, "box": [bv[0].x, bv[1].y, bv[2].z],
                           "topology": {"bonds": [], "exclusions": "1-2"},
                           "masses": {"file": "masses.npy"}, "initial_state": {"file": "state_step0.npz"}},
                "contract": {"units": {"length": "nm", "energy": "kJ/mol", "time": "ps"},
                             "precision": {"policy": "float64"}, "operators_declared": [o["name"] for o in ops]},
                "operators": ops, "integrator": {"type": "velocity_verlet", "dt_ps": 0.002},
                "execution": {"trace": {k: False for k in ("dot", "json_ir", "timeline", "buffer_lifetimes",
                                                           "write_counts")}, "determinism_level": "run_to_run"},
                "validation": {"oracle": ["cpu_fp64"], "nve_steps": 1,
                               "tolerance_policy": {"path": "tolerance/kernelcraft-v0/base.json", "version": "0.1.0"},
                               "compare_intermediates": True}}, gmap

    def native(K):
        def build():
            o = []
            for kind, name, x1, x2, k, ref0, g in cvs(K):
                if kind == "d":
                    b = mm.CustomBondForce(f"0.5*{g}*(r-{ref0!r})^2")
                    b.addGlobalParameter(g, k)
                    b.addBond(x1, x2, [])
                    b.setUsesPeriodicBoundaryConditions(True)
                    o.append(b)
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
                    o.append(cv)
            return o
        return build

    ref = {2: "openmm_native", 8: "kernelcraft:fused", 32: "kernelcraft:fused"}  # d4v 长计时的实测最快
    allok, res_all = True, {}
    for K in (2, 8, 32):
        spec, gmap = spec_of(K)
        region, dec = region_bench.decide(lib, spec, consts, alternatives=None,
                                          force_benchmark=True, harness=harness,
                                          alternative_forces={"openmm_native": native(K)}, globals_map=gmap)
        ok = dec["chosen"] == ref[K]
        allok = allok and ok
        res_all[K] = dec
        print(f"K={K:2d} mode {dec['mode']} measured_in {dec.get('measured_in')} chosen {dec['chosen']} "
              f"(d4v fastest {ref[K]}) {'AGREE' if ok else 'DISAGREE'}; bench {dec.get('openmm_bench_s', 0):.1f} s, "
              f"decide {dec['decide_s']:.1f} s")
        print(f"      measured µs/step: {', '.join(f'{k}={v:.1f}' for k, v in dec['measured_us'].items())}; "
              f"base {dec.get('openmm_base_us', 0):.1f}")
        if region is not None:
            print("      explain_lines:", region["explain_lines"])
    json.dump(res_all, open(os.path.join(out, "d5b.json"), "w"), indent=1, ensure_ascii=False)
    print("ALL AGREE" if allok else "SOME DISAGREE")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
