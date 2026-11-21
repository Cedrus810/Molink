"""查清共存 Context 里 DeepmdForce 误差变大的原因（RESULTS.md §2；用户 2026-11-19："可以先查清楚"）。

同一进程、同一构型（phaseA md，306 原子，mixed），只差一个因素的几个 Context，比 DeepmdForce 那组（group 2）：
  A  DeepmdForce
  B  DeepmdForce + 参数全 0 的 NonbondedForce（CutoffPeriodic 0.6 nm）
  B5 同 B，但 cutoff 0.5 nm（phaseA 当时用的）
  C  DeepmdForce + MOLINKForce(jax_probe，306 原子链，不用邻居表、不要 NonbondedForce)
  D  DeepmdForce + NonbondedForce + MOLINKForce(jax_dpa4)（原共存 Context）
  N  DeepmdForce + NonbondedForce(NoCutoff)（OpenMM 不建邻居表、不重排）
每个 Context 求两次（重复性），另取一次 DeepmdForce 读到的盒子 / 坐标无关量：与 A 的差、与 deepmd 参照的差。
"""
import json
import os

import numpy as np
import openmm as mm
import openmm.unit as u

PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
PT2 = os.environ.get("COEXIST_PT2", "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-20_dpa4_triton_levels/frozen_dpa4_mini_graph_t2.pt2")
JAXM = os.environ.get("COEXIST_JAXM", "/home/ruigengji/molink/experiments/2026-11-19_dpa4_openmm/models_all/cubic")
PROBE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_n306")
KJ = u.kilojoule_per_mole
KJNM = u.kilojoule_per_mole / u.nanometer


def main():
    mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
    import molinkforce
    import openmm_nativeml as nml
    c = np.load(f"{PHASEA}/cfg.npz")
    o = np.load(f"{PHASEA}/omm.npz")
    ref = np.load(f"{PHASEA}/ref.npz")
    sym = [str(s) for s in c["cubic/sym"]]
    box = c["cubic/box"]
    pos = o["md/pos"]
    meta = json.load(open(f"{JAXM}/meta.json"))
    cuda = mm.Platform.getPlatformByName("CUDA")
    print(f"LD_PRELOAD {os.environ.get('LD_PRELOAD', '(none)')} | pt2 {os.path.basename(PT2)}", flush=True)

    def nonbonded(method, cutoff):
        nb = mm.NonbondedForce()
        nb.setNonbondedMethod(method)
        if cutoff:
            nb.setCutoffDistance(cutoff)
        for _ in sym:
            nb.addParticle(0.0, 0.1, 0.0)
        nb.setForceGroup(0)
        return nb

    def system(extra):
        s = mm.System()
        for x in sym:
            s.addParticle({"H": 1.008, "O": 15.999}.get(x, 12.0))
        s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
        if "nb6" in extra:
            s.addForce(nonbonded(mm.NonbondedForce.CutoffPeriodic, 0.6))
        if "nb5" in extra:
            s.addForce(nonbonded(mm.NonbondedForce.CutoffPeriodic, 0.5))
        if "nbno" in extra:
            s.addForce(nonbonded(mm.NonbondedForce.NoCutoff, None))
        if "probe" in extra:
            f = molinkforce.MOLINKForce("abi.module")
            f.setModuleLibrary(os.environ["MOLINK_JAX_PROBE_LIB"])
            f.setModuleConfig(json.dumps({"plugin": os.environ["MOLINK_PJRT_PLUGIN"],
                                          "executable": f"{PROBE}/model.pjrt", "weights": f"{PROBE}/weights.bin"}))
            f.setForceGroup(1)
            s.addForce(f)
        if "dpa4" in extra:
            f = molinkforce.MOLINKForce("abi.module")
            f.setModuleLibrary(os.environ["MOLINK_JAX_DPA4_LIB"])
            f.setModuleConfig(json.dumps({"plugin": os.environ["MOLINK_PJRT_PLUGIN"],
                                          "executable": f"{JAXM}/model.pjrt", "meta": f"{JAXM}/meta.json"}))
            f.addNeighborList("dpa4", list(range(len(sym))), [], meta["rcut_nm"])
            f.setForceGroup(1)
            s.addForce(f)
        d = nml.DeepmdForce(PT2, sym, charge=0, multiplicity=1, periodic=True)
        d.setForceGroup(2)
        s.addForce(d)
        return s

    def grp(ctx, g):
        st = ctx.getState(getEnergy=True, getForces=True, groups={g})
        return st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM))

    er, fr = float(ref["md/E"]), ref["md/F"]
    prec = os.environ.get("DIAG_PRECISION", "mixed")
    only = os.environ.get("DIAG_CASES")
    cases = [("A", ()), ("B", ("nb6",)), ("B5", ("nb5",)), ("N", ("nbno",)), ("C", ("probe",)), ("D", ("nb6", "dpa4"))]
    if only:
        cases = [x for x in cases if x[0] in only.split(",")]
    print(f"precision {prec}", flush=True)
    base = None
    for tag, extra in cases:
        ctx = mm.Context(system(extra), mm.VerletIntegrator(0.0005), cuda, {"Precision": prec})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
        ctx.setPositions([mm.Vec3(*p) for p in pos])
        e1, f1 = grp(ctx, 2)
        e2, f2 = grp(ctx, 2)
        if base is None:
            base = (e1, f1)
        print(f"  {tag:2s} {'+'.join(extra) or 'DeepmdForce only':16s}: vs ref |dE| {abs(e1 - er):.3g} max|dF| "
              f"{float(np.max(np.abs(f1 - fr))):.3g} | vs A |dE| {abs(e1 - base[0]):.3g} max|dF| "
              f"{float(np.max(np.abs(f1 - base[1]))):.3g} | repeat |dE| {abs(e2 - e1):.3g} "
              f"max|dF| {float(np.max(np.abs(f2 - f1))):.3g}", flush=True)
        del ctx


if __name__ == "__main__":
    main()
