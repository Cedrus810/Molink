"""PythonForce 开销基准: 与 bench_kokkos_force.cpp 同体系、同约束、同积分与计时口径。

  python benchmarks/bench_pythonforce.py <system_dir> <single|mixed|double> <variant> <steps> <reps> [warm]
    base       体系原样
    cef        + CustomExternalForce(与 C++ 基准同一对照, 用来核对两套计时口径一致)
    py_numpy   + PythonForce, NumPy 计算位置约束
    py_jax     + PythonForce, JAX(GPU, jit)计算能量, 力由自动微分得到; 整份坐标进 JAX, 整份力出 JAX

约束: k=1000 kJ/mol/nm^2, 参考位置 = 初始坐标, 原子见 restrained.txt; 正交盒最小镜像。
约束力放 force group 1; 热身后核对 group 1 能量 = NumPy 公式值(相对差打印为 check_rel)。
积分: LangevinMiddleIntegrator 300 K, 1/ps, 2 fs, seed 1。计时: 热身后每次重复 step(steps) + getState(positions)。
输出一行 "BENCH ..."(字段与 C++ 基准一致)。
"""
import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # JAX 不要预占 75% 显存, 与 OpenMM 共卡

import numpy as np
import openmm
from openmm import unit

K = 1000.0
RESTRAINT_GROUP = 1


def load(system_dir):
    with open(os.path.join(system_dir, "system.xml")) as f:
        system = openmm.XmlSerializer.deserialize(f.read())
    with open(os.path.join(system_dir, "state.xml")) as f:
        state = openmm.XmlSerializer.deserialize(f.read())
    idx = np.loadtxt(os.path.join(system_dir, "restrained.txt"), dtype=np.int64)
    return system, state, idx


def box_lengths(box):
    b = np.array([[v.value_in_unit(unit.nanometer) for v in vec] for vec in box])
    if np.count_nonzero(b - np.diag(np.diag(b))):
        raise ValueError("only orthorhombic boxes are supported")
    return np.diag(b).copy()


def numpy_energy(pos, idx, ref, L):
    d = pos[idx] - ref
    d -= L * np.round(d / L)
    return 0.5 * K * float(np.sum(d * d)), d


def make_numpy_compute(n, idx, ref):
    def compute(state):
        pos = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        L = box_lengths(state.getPeriodicBoxVectors())
        energy, d = numpy_energy(pos, idx, ref, L)
        force = np.zeros((n, 3))
        force[idx] = -K * d
        return energy, force
    return compute


def make_jax_compute(n, idx, ref):
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    idx_d, ref_d = jnp.asarray(idx), jnp.asarray(ref)

    def energy_fn(pos, L):
        d = pos[idx_d] - ref_d
        d = d - L * jnp.round(d / L)
        return 0.5 * K * jnp.sum(d * d)

    value_and_grad = jax.jit(jax.value_and_grad(energy_fn))

    def compute(state):
        pos = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        L = box_lengths(state.getPeriodicBoxVectors())
        energy, grad = value_and_grad(jnp.asarray(pos), jnp.asarray(L))
        return float(energy), -np.asarray(grad)
    return compute


def main():
    system_dir, precision, variant, steps, reps = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    warm = int(sys.argv[6]) if len(sys.argv) > 6 else 500
    system, state0, idx = load(system_dir)
    pos0 = state0.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    ref = pos0[idx].copy()
    n = system.getNumParticles()

    if variant == "cef":
        force = openmm.CustomExternalForce("0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2")
        force.addGlobalParameter("k", K)
        for name in ("x0", "y0", "z0"):
            force.addPerParticleParameter(name)
        for i, r in zip(idx, ref):
            force.addParticle(int(i), list(r))
    elif variant in ("py_numpy", "py_jax"):
        make = make_numpy_compute if variant == "py_numpy" else make_jax_compute
        force = openmm.PythonForce(make(n, idx, ref))
        force.setUsesPeriodicBoundaryConditions(True)
    elif variant != "base":
        raise SystemExit(f"unknown variant {variant}")
    if variant != "base":
        force.setForceGroup(RESTRAINT_GROUP)
        system.addForce(force)

    integrator = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds)
    integrator.setRandomNumberSeed(1)
    context = openmm.Context(system, integrator, openmm.Platform.getPlatformByName("CUDA"), {"Precision": precision})
    context.setPeriodicBoxVectors(*state0.getPeriodicBoxVectors())
    context.setPositions(state0.getPositions())
    context.setVelocitiesToTemperature(300 * unit.kelvin, 1)

    t0 = time.perf_counter()
    integrator.step(warm)
    context.getState(getPositions=True)
    warm_s = time.perf_counter() - t0

    check_rel = float("nan")
    if variant != "base":
        st = context.getState(getPositions=True, getEnergy=True, groups={RESTRAINT_GROUP})
        e_ctx = st.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        L = box_lengths(st.getPeriodicBoxVectors())
        e_np, _ = numpy_energy(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer), idx, ref, L)
        check_rel = abs(e_ctx - e_np) / max(1.0, abs(e_np))

    per_step = []
    for _ in range(reps):
        t = time.perf_counter()
        integrator.step(steps)
        context.getState(getPositions=True)
        per_step.append((time.perf_counter() - t) * 1e6 / steps)
    s = sorted(per_step)
    med = s[len(s) // 2]
    print(f"BENCH system={os.path.basename(os.path.normpath(system_dir))} atoms={n} restrained={len(idx)} "
          f"precision={precision} variant={variant} steps={steps} reps={reps} warm={warm} warm_s={warm_s:.2f} "
          f"us_per_step_median={med:.2f} min={s[0]:.2f} max={s[-1]:.2f} ns_per_day={172800.0 / med:.1f} "
          f"check_rel={check_rel:.2e} all=[{','.join(f'{u:.2f}' for u in per_step)}]", flush=True)


if __name__ == "__main__":
    main()
