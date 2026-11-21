"""同一进程、同一 System 里同时用 OpenMMML-DPA4C 的 DeepmdForce（libtorch / libdeepmd）与 MOLINK 的 MOLINKForce（jax_dpa4，PJRT）。

用户 2026-11-19："那么 就是直接给人家直接接molink 里面也是可以的"；"先这么走。 openmm_dpa4c 就是 openmm_dev 克隆出来的分支"。
目的：确认两个插件能装进同一进程、在同一个 Context 里各自算对（契约 adapter.type = openmm_force 的前提）。

环境：openmm_dpa4c（生产，只运行）；PYTHONPATH = OpenMMML-DPA4C/build/python : MOLINK np 构建的 python。
体系：phaseA 的 MD 后构型（306 原子水，立方 1.5 nm）。force group：0 = 参数全 0 的 NonbondedForce（给 MOLINK 邻居表用），
1 = MOLINKForce(jax_dpa4)，2 = DeepmdForce（.pt2 2 档）。
输出：各组单点与 deepmd 参照之差（各跑两次看重复性）；计时（Verlet 0.5 fs，mixed，预热 20 步，100 步）：
  只有 DeepmdForce 的 Context（进程里已装载 MOLINK 插件）、两个都有的 Context。
"""
import json
import os
import sys
import time

import numpy as np
import openmm as mm
import openmm.unit as u

PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
PT2 = os.environ.get("COEXIST_PT2", "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-20_dpa4_triton_levels/frozen_dpa4_mini_graph_t2.pt2")
JAXM = os.environ.get("COEXIST_JAXM", "/home/ruigengji/molink/experiments/2026-11-19_dpa4_openmm/models_all/cubic")
KJ = u.kilojoule_per_mole
KJNM = u.kilojoule_per_mole / u.nanometer


def main():
    loaded = mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
    import molinkforce
    import openmm_nativeml as nml
    print(f"OpenMM {mm.Platform.getOpenMMVersion()} | MOLINK plugins {[os.path.basename(p) for p in loaded]} | "
          f"openmm_nativeml {os.path.dirname(nml.__file__)} | LD_PRELOAD {os.environ.get('LD_PRELOAD', '(none)')}",
          flush=True)
    c = np.load(f"{PHASEA}/cfg.npz")
    o = np.load(f"{PHASEA}/omm.npz")
    ref = np.load(f"{PHASEA}/ref.npz")
    sym = [str(s) for s in c["cubic/sym"]]
    box = c["cubic/box"]
    pos = o["md/pos"]
    meta = json.load(open(f"{JAXM}/meta.json"))
    cuda = mm.Platform.getPlatformByName("CUDA")

    def system(with_jax, with_deepmd):
        s = mm.System()
        for x in sym:
            s.addParticle({"H": 1.008, "O": 15.999}.get(x, 12.0))
        s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
        if with_jax:
            nb = mm.NonbondedForce()
            nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
            nb.setCutoffDistance(0.6)
            for _ in sym:
                nb.addParticle(0.0, 0.1, 0.0)
            nb.setForceGroup(0)
            s.addForce(nb)
            f = molinkforce.MOLINKForce("abi.module")
            f.setModuleLibrary(os.environ["MOLINK_JAX_DPA4_LIB"])
            f.setModuleConfig(json.dumps({"plugin": os.environ["MOLINK_PJRT_PLUGIN"],
                                          "executable": f"{JAXM}/model.pjrt", "meta": f"{JAXM}/meta.json"}))
            f.addNeighborList("dpa4", list(range(len(sym))), [], meta["rcut_nm"])
            f.setForceGroup(1)
            s.addForce(f)
        if with_deepmd:
            d = nml.DeepmdForce(PT2, sym, charge=0, multiplicity=1, periodic=True)
            d.setForceGroup(2)
            s.addForce(d)
        return s

    def context(s):
        integ = mm.VerletIntegrator(0.0005)
        ctx = mm.Context(s, integ, cuda, {"Precision": "mixed"})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
        ctx.setPositions([mm.Vec3(*p) for p in pos])
        return ctx, integ

    def grp(ctx, g):
        st = ctx.getState(getEnergy=True, getForces=True, groups={g})
        return st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM))

    er, fr = float(ref["md/E"]), ref["md/F"]
    print("[single point] md configuration, mixed; differences vs deepmd reference (kJ/mol, kJ/mol/nm)", flush=True)
    results = {}
    for label, wj, wd in (("deepmd only", False, True), ("jax_dpa4 only", True, False), ("both", True, True)):
        t0 = time.perf_counter()
        ctx, _ = context(system(wj, wd))
        tc = time.perf_counter() - t0
        for g, name in ((1, "jax_dpa4"), (2, "DeepmdForce")):
            if (g == 1 and not wj) or (g == 2 and not wd):
                continue
            e1, f1 = grp(ctx, g)
            e2, f2 = grp(ctx, g)
            results[(label, name)] = (e1, f1)
            print(f"  {label:14s} {name:11s}: Context {tc:.1f}s | |dE| {abs(e1 - er):.3g} max|dF| "
                  f"{float(np.max(np.abs(f1 - fr))):.3g} | repeat |dE| {abs(e2 - e1):.3g} "
                  f"max|dF| {float(np.max(np.abs(f2 - f1))):.3g}", flush=True)
        del ctx
    for name in ("jax_dpa4", "DeepmdForce"):
        a = results[(("jax_dpa4 only" if name == "jax_dpa4" else "deepmd only"), name)]
        b = results[("both", name)]
        print(f"  {name}: alone vs together |dE| {abs(a[0] - b[0]):.3g} max|dF| {float(np.max(np.abs(a[1] - b[1]))):.3g}",
              flush=True)

    print("[timing] Verlet 0.5 fs, mixed, 20 warm-up + 100 steps", flush=True)
    for label, wj, wd in (("deepmd only", False, True), ("jax_dpa4 only", True, False), ("both", True, True)):
        ctx, integ = context(system(wj, wd))
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 2026)
        integ.step(20)
        ctx.getState(getEnergy=True)
        t0 = time.perf_counter()
        integ.step(100)
        e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ)
        print(f"  {label:14s}: {(time.perf_counter() - t0) / 100 * 1e3:.2f} ms/step (final PE {e:.3f}, finite "
              f"{bool(np.isfinite(e))})", flush=True)
        del ctx


if __name__ == "__main__":
    main()
