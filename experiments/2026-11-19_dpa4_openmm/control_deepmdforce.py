"""同卡对照：OpenMMML-DPA4C 的 DeepmdForce（libdeepmd，.pt2 2 档产物）在与 jax_dpa4 相同条件下的 ms/步。

条件与 sdk/examples/jax_dpa4/test_jax_dpa4_openmm.py 的 timing 相同：phaseA 的 MD 后构型（306 原子，立方 1.5 nm），
Verlet 0.5 fs，mixed，300 K 初速 seed 2026，预热 20 步后计时 --steps 步。另报一次单点与 deepmd 参照之差（核对用的是同一模型）。
环境：openmm_dpa4c（生产，只运行），PYTHONPATH=/home/ruigengji/OpenMMML-DPA4C/build/python（构建按原样使用）。
写法照 OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/phaseA_checks.py 的 make_context。
"""
import argparse
import time

import numpy as np

PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
MODEL = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-20_dpa4_triton_levels/frozen_dpa4_mini_graph_t2.pt2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    import openmm as mm
    import openmm_nativeml as nml
    from openmm import unit

    c = np.load(f"{PHASEA}/cfg.npz")
    o = np.load(f"{PHASEA}/omm.npz")
    ref = np.load(f"{PHASEA}/ref.npz")
    sym = [str(s) for s in c["cubic/sym"]]
    box = c["cubic/box"]
    pos = o["md/pos"]
    s = mm.System()
    for x in sym:
        s.addParticle({"H": 1.008, "O": 15.999}.get(x, 12.0))
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
    f = nml.DeepmdForce(a.model, sym, charge=0, multiplicity=1, periodic=True)
    s.addForce(f)
    integ = mm.VerletIntegrator(0.0005)
    ctx = mm.Context(s, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
    ctx.setPositions([mm.Vec3(*p) for p in pos])
    st = ctx.getState(getEnergy=True, getForces=True)
    e = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    F = np.asarray(st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))
    print(f"[control] single point md: |dE| {abs(e - float(ref['md/E'])):.3g} max|dF| "
          f"{float(np.max(np.abs(F - ref['md/F']))):.3g} vs deepmd reference", flush=True)
    ctx.setVelocitiesToTemperature(300 * unit.kelvin, 2026)
    integ.step(20)
    ctx.getState(getEnergy=True)
    t0 = time.perf_counter()
    integ.step(a.steps)
    ctx.getState(getEnergy=True)
    dt = (time.perf_counter() - t0) / a.steps
    print(f"[control] DeepmdForce t2 cubic 306 atoms, mixed: {dt * 1e3:.2f} ms/step ({a.steps} steps)", flush=True)


if __name__ == "__main__":
    main()
