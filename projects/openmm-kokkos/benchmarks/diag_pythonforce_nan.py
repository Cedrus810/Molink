"""诊断: water_9nm 上 PythonForce 偶发 "Particle coordinate is NaN" 出在哪一段。

与 bench_pythonforce.py 同体系同参数(mixed, 热身 200, 100 步 × 5), 仍用 step(100) 整段积分,
只在回调里记录环形缓冲(首次收到非有限坐标为止的最近 8 次): 输入坐标是否有限、距上次回调的最大原子位移(最小镜像)、
返回力是否有限与最大分量、能量。出 NaN 时打印缓冲, 用来区分:
  输入坐标先异常 -> 体系先因别处炸了; 返回力异常 -> 计算函数的问题;
  二者都正常而下一步 NaN -> 力交给 OpenMM 之后的问题。

  python benchmarks/diag_pythonforce_nan.py <py_numpy|py_jax> [max_runs]
  python benchmarks/diag_pythonforce_nan.py forcecheck <py_numpy|py_jax|py_zero|cef>[_sync] [trials]   (首次求力的力比对 + 1 步)
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import openmm
from openmm import unit

import bench_pythonforce as bp

SYSTEM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "systems", "water_9nm")


def run_once(variant, run):
    system, state0, idx = bp.load(SYSTEM_DIR)
    pos0 = state0.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    ref = pos0[idx].copy()
    n = system.getNumParticles()
    inner = (bp.make_numpy_compute if variant == "py_numpy" else bp.make_jax_compute)(n, idx, ref)
    log = collections.deque(maxlen=8)
    last = {"pos": None, "call": 0, "frozen": False}  # frozen: 首次收到非有限坐标后停止记录, 保留出事前的记录

    def compute(state):
        pos = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        L = bp.box_lengths(state.getPeriodicBoxVectors())
        energy, force = inner(state)
        rec = {"call": last["call"], "pos_finite": bool(np.isfinite(pos).all()),
               "force_finite": bool(np.isfinite(force).all()), "max_abs_force": float(np.max(np.abs(force))),
               "energy": float(energy), "max_disp": float("nan"), "force_dtype": str(np.asarray(force).dtype),
               "force_contig": bool(np.asarray(force).flags.c_contiguous)}
        if last["pos"] is not None and rec["pos_finite"]:
            d = pos - last["pos"]
            d -= L * np.round(d / L)
            rec["max_disp"] = float(np.max(np.abs(d)))
        last["pos"] = pos.copy()
        last["call"] += 1
        if not last["frozen"]:
            log.append(rec)
            last["frozen"] = not rec["pos_finite"]
        return energy, force

    force = openmm.PythonForce(compute)
    force.setUsesPeriodicBoundaryConditions(True)
    force.setForceGroup(bp.RESTRAINT_GROUP)
    system.addForce(force)
    integrator = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds)
    integrator.setRandomNumberSeed(1)
    context = openmm.Context(system, integrator, openmm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    context.setPeriodicBoxVectors(*state0.getPeriodicBoxVectors())
    context.setPositions(state0.getPositions())
    context.setVelocitiesToTemperature(300 * unit.kelvin, 1)
    try:
        integrator.step(200)
        context.getState(getPositions=True)
        for _ in range(5):
            integrator.step(100)
            context.getState(getPositions=True)
    except openmm.OpenMMException as e:
        print(f"run {run}: {variant} FAILED after {last['call']} callbacks: {e}")
        for rec in log:
            print("   ", rec)
        return True
    print(f"run {run}: {variant} ok ({last['call']} callbacks; last max_disp {log[-1]['max_disp']:.3e} nm, "
          f"max|F| {log[-1]['max_abs_force']:.1f}, dtype {log[-1]['force_dtype']}, contiguous {log[-1]['force_contig']})")
    return False


def main():
    variant = sys.argv[1]
    max_runs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    for run in range(1, max_runs + 1):
        if run_once(variant, run):
            break


if __name__ == "__main__" and (len(sys.argv) < 2 or sys.argv[1] != "forcecheck"):
    main()


def _zero_force(state):
    return 0.0, np.zeros((state.getPositions(asNumpy=True).shape[0], 3))


def force_check(variant, trials):
    """不积分: 新建 Context 后首次求力, 比较 OpenMM 实际用的 group 1 力与回调返回的力; 再走 1 步看坐标是否 NaN。"""
    system0, state0, idx = bp.load(SYSTEM_DIR)
    pos0 = state0.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    ref = pos0[idx].copy()
    n = system0.getNumParticles()
    # 对照: cef = 同一约束的原生 CustomExternalForce; py_zero = PythonForce 回调恒返回 0 能量、0 力。
    # *_sync: 另挂一个恒为零的 PythonForce(group 2)。按上游 CommonCalcPythonForceKernel::initialize,
    # System 中有其他 PythonForce/CustomCPPForce 时 useWorkerThread=false, 回调改在主线程同步执行。
    sync = variant.endswith("_sync")
    variant = variant[:-len("_sync")] if sync else variant
    if variant == "py_zero":
        inner = lambda state: (0.0, np.zeros((n, 3)))
    elif variant != "cef":
        inner = (bp.make_numpy_compute if variant == "py_numpy" else bp.make_jax_compute)(n, idx, ref)
    returned = {}

    def compute(state):
        energy, force = inner(state)
        returned["force"] = np.array(force, copy=True)
        return energy, force

    for t in range(1, trials + 1):
        system, _, _ = bp.load(SYSTEM_DIR)
        if variant == "cef":
            force = openmm.CustomExternalForce("0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2")
            force.addGlobalParameter("k", bp.K)
            for name in ("x0", "y0", "z0"):
                force.addPerParticleParameter(name)
            for i, r in zip(idx, ref):
                force.addParticle(int(i), list(r))
        else:
            force = openmm.PythonForce(compute)
            force.setUsesPeriodicBoundaryConditions(True)
        force.setForceGroup(bp.RESTRAINT_GROUP)
        system.addForce(force)
        if sync:
            dummy = openmm.PythonForce(_zero_force)
            dummy.setForceGroup(2)
            system.addForce(dummy)
        integrator = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds)
        integrator.setRandomNumberSeed(1)
        context = openmm.Context(system, integrator, openmm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
        context.setPeriodicBoxVectors(*state0.getPeriodicBoxVectors())
        context.setPositions(state0.getPositions())
        context.setVelocitiesToTemperature(300 * unit.kelvin, 1)
        diffs = []
        for _ in range(2 if variant != "cef" else 0):
            f = context.getState(getForces=True, groups={bp.RESTRAINT_GROUP}).getForces(asNumpy=True).value_in_unit(
                unit.kilojoules_per_mole / unit.nanometer)
            diffs.append(float(np.max(np.abs(f - returned["force"]))))
        integrator.step(1)
        p = context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        d = ", ".join(f"{x:.3e}" for x in diffs) or "n/a"
        print(f"trial {t}: group-1 force max|OpenMM - returned| = {d}; "
              f"after 1 step positions finite: {bool(np.isfinite(p).all())}", flush=True)
        del context, integrator


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "forcecheck":
    force_check(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 20)
