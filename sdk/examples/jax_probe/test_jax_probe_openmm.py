"""jax_probe 在真 OpenMM（CUDA 平台）里的验收（docs/JAX_MLP_DESIGN.md §4.2 第 2 步）。

[1] 单点：MOLINKForce("abi.module") + jax_probe 与同参数 HarmonicBondForce 比能量 / 力，single / mixed / double；
    参照 = Reference 平台 HarmonicBondForce（double）。判据：jax_probe 对参照的误差 ≤ 10 × 同精度下 CUDA
    HarmonicBondForce 对参照的误差（两者都是 float32 坐标 + float32 运算，应同量级；10 倍是量级判据，不是噪声拟合），
    且 double 精度下另设下限 1e-4 相对误差（jax_probe 内部固定 float32，CUDA double 的 HarmonicBondForce 误差接近 0，
    不能拿它当噪声尺度；1e-4 ≈ float32 ε 1.2e-7 × 链上累加与开方放大的余量）。
[2] 闭环：只带 jax_probe 的体系跑 Langevin（mixed），每 500 步把坐标拿到 Reference HarmonicBondForce 上复算比对，
    能量有限、平均键长接近 r0。
[3] 计时：同一体系 jax_probe vs HarmonicBondForce 各跑 2000 步（mixed），µs/步。
环境: PYTHONPATH=<build>/cuda/python, OPENMM_KOKKOS_PLUGIN_DIR=<build>/cuda/plugins,
      MOLINK_JAX_PROBE_LIB=<libmolink_jax_probe.so>, MOLINK_PJRT_PLUGIN=<xla_cuda_plugin.so>
用法: test_jax_probe_openmm.py <model_dir_small> <model_dir_timing>
退出码 1 = 有 FAIL 或异常。
"""
import json
import math
import os
import sys
import time

import numpy as np
import openmm as mm
import openmm.unit as u

import molinkforce

failures = 0
KJ = u.kilojoule_per_mole
KJNM = u.kilojoule_per_mole / u.nanometer


def check(ok, what):
    global failures
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}", flush=True)
    if not ok:
        failures += 1


def load_model(d):
    meta = json.load(open(os.path.join(d, "meta.json")))
    meta["dir"] = d
    meta["pairs"] = [(i, i + 1) for i in range(meta["n_pairs"])]
    return meta


def chain_positions(n, r0, seed):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    lengths = r0 + rng.uniform(-0.03, 0.03, size=n)
    p = np.cumsum(v * lengths[:, None], axis=0)
    return p - p.mean(axis=0)


def build(meta, jax_group=None, hbf_group=None):
    s = mm.System()
    for _ in range(meta["n_atoms"]):
        s.addParticle(12.0)
    if jax_group is not None:
        f = molinkforce.MOLINKForce("abi.module")
        f.setModuleLibrary(os.environ["MOLINK_JAX_PROBE_LIB"])
        f.setModuleConfig(json.dumps({
            "plugin": os.environ["MOLINK_PJRT_PLUGIN"],
            "executable": os.path.join(meta["dir"], "model.pjrt"),
            "weights": os.path.join(meta["dir"], "weights.bin")}))
        f.setForceGroup(jax_group)
        s.addForce(f)
    if hbf_group is not None:
        h = mm.HarmonicBondForce()
        for i, j in meta["pairs"]:
            h.addBond(i, j, meta["r0"], meta["k"])
        h.setForceGroup(hbf_group)
        s.addForce(h)
    return s


def eval_group(ctx, group):
    st = ctx.getState(getEnergy=True, getForces=True, groups={group})
    return st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM))


def errs(e, f, e_ref, f_ref):
    return abs(e - e_ref), float(np.max(np.abs(f - f_ref)))


def section_single_point(meta, cuda, ref_ctx):
    print(f"[1 single point, N={meta['n_atoms']}] jax_probe vs HarmonicBondForce; reference = Reference platform double")
    pos = chain_positions(meta["n_atoms"], meta["r0"], 11)
    ref_ctx.setPositions(pos)
    e_ref, f_ref = eval_group(ref_ctx, 0)
    fmax = float(np.max(np.abs(f_ref)))
    print(f"  reference E = {e_ref:.10g} kJ/mol, max|F| = {fmax:.6g}")
    for prec in ("single", "mixed", "double"):
        t0 = time.perf_counter()
        ctx = mm.Context(build(meta, jax_group=1, hbf_group=2), mm.VerletIntegrator(0.001), cuda, {"Precision": prec})
        t_ctx = time.perf_counter() - t0
        ctx.setPositions(pos)
        ej, fj = eval_group(ctx, 1)
        eh, fh = eval_group(ctx, 2)
        dej, dfj = errs(ej, fj, e_ref, f_ref)
        deh, dfh = errs(eh, fh, e_ref, f_ref)
        floor_f = 1e-4 * fmax
        floor_e = 1e-4 * abs(e_ref)
        print(f"  {prec:6s}: Context {t_ctx * 1e3:.0f} ms | jax |dE|={dej:.3g} max|dF|={dfj:.3g} | "
              f"HBF-CUDA |dE|={deh:.3g} max|dF|={dfh:.3g}")
        check(dfj <= max(10 * dfh, floor_f if prec == "double" else 0.0) and
              dej <= max(10 * deh, floor_e if prec == "double" else 0.0),
              f"{prec}: jax_probe error within 10x of CUDA HarmonicBondForce"
              + (" (double: or 1e-4 relative)" if prec == "double" else ""))
        # 第二次求值（缓冲已存在、走 enqueue 常规路径）结果相同
        ej2, fj2 = eval_group(ctx, 1)
        check(ej2 == ej and np.array_equal(fj2, fj), f"{prec}: repeat evaluation bitwise identical")
        del ctx


def section_closed_loop(meta, cuda, ref_ctx, steps=5000, chunk=500):
    print(f"[2 closed loop, N={meta['n_atoms']}] Langevin 300 K, 1 fs, mixed, only jax_probe; check every {chunk} steps")
    ctx = mm.Context(build(meta, jax_group=0), mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond,
                                                                            0.001 * u.picoseconds),
                     cuda, {"Precision": "mixed"})
    ctx.setPositions(chain_positions(meta["n_atoms"], meta["r0"], 12))
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 3)
    integ = ctx.getIntegrator()
    worst_f = worst_e = 0.0
    finite = True
    bond_means = []
    for done in range(chunk, steps + 1, chunk):
        integ.step(chunk)
        st = ctx.getState(getEnergy=True, getForces=True, getPositions=True)
        e = st.getPotentialEnergy().value_in_unit(KJ)
        f = np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM))
        x = np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer))
        finite &= math.isfinite(e) and bool(np.all(np.isfinite(f)))
        ref_ctx.setPositions(x)
        e_ref, f_ref = eval_group(ref_ctx, 0)
        de, df = errs(e, f, e_ref, f_ref)
        rel_f = df / max(float(np.max(np.abs(f_ref))), 1e-30)
        worst_f, worst_e = max(worst_f, rel_f), max(worst_e, de / max(abs(e_ref), 1e-30))
        b = np.linalg.norm(x[1:] - x[:-1], axis=1)
        bond_means.append(float(b.mean()))
        print(f"  step {done:5d}: E={e:.6g} E_ref={e_ref:.6g} |dE|/|E|={de / max(abs(e_ref), 1e-30):.2e} "
              f"max|dF|/max|F|={rel_f:.2e} mean bond {b.mean():.5f} nm")
    check(finite, "energies and forces finite through the run")
    check(worst_f < 1e-4 and worst_e < 1e-4, f"forces/energy match double reference along the trajectory "
          f"(worst rel dF {worst_f:.2e}, rel dE {worst_e:.2e}; bound 1e-4 as in [1] double)")
    # 平衡态键长分布 P(r) ∝ r² exp(−k(r−r0)²/2kT)（3D 的 r² 雅可比；第一版判据漏了它，误以为平均值≈r0）。
    # 精确 <r> 数值积分；σ = sqrt(kT/k) ≈ 0.05 nm。容差 0.01 nm：10 个时刻 × 63 根键，相关时间按 ~0.7 ps 振动周期估，
    # 独立样本约 10×63 量级，均值标准误 ≈ 0.05/sqrt(600) ≈ 0.002 nm，0.01 约 5 倍。
    kT = 0.0083144626 * 300.0
    r = np.linspace(1e-6, meta["r0"] + 20 * math.sqrt(kT / meta["k"]), 200001)
    w = r ** 2 * np.exp(-meta["k"] * (r - meta["r0"]) ** 2 / (2 * kT))
    r_mean = float(np.sum(r * w) / np.sum(w))
    check(abs(np.mean(bond_means) - r_mean) < 0.01,
          f"mean bond length {np.mean(bond_means):.4f} nm vs equilibrium <r> {r_mean:.4f} nm (|d| < 0.01)")
    del ctx


def section_timing(meta, cuda, steps=2000):
    print(f"[3 timing, N={meta['n_atoms']}] VerletIntegrator 1 fs, mixed, {steps} steps after 200 warm-up")
    out = {}
    for label, kw in (("HarmonicBondForce", {"hbf_group": 0}), ("jax_probe", {"jax_group": 0})):
        ctx = mm.Context(build(meta, **kw), mm.VerletIntegrator(0.001), cuda, {"Precision": "mixed"})
        ctx.setPositions(chain_positions(meta["n_atoms"], meta["r0"], 13))
        integ = ctx.getIntegrator()
        integ.step(200)
        ctx.getState(getEnergy=True)
        t0 = time.perf_counter()
        integ.step(steps)
        ctx.getState(getEnergy=True)
        out[label] = (time.perf_counter() - t0) / steps * 1e6
        print(f"  {label:18s}: {out[label]:.1f} us/step")
        del ctx
    print(f"  jax_probe - HarmonicBondForce = {out['jax_probe'] - out['HarmonicBondForce']:.1f} us/step")


def main():
    small, timing = load_model(sys.argv[1]), load_model(sys.argv[2])
    loaded = mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
    print("plugins:", [os.path.basename(p) for p in loaded], "| OpenMM", mm.Platform.getOpenMMVersion(),
          "| LD_PRELOAD:", os.environ.get("LD_PRELOAD", "(none)"), flush=True)
    cuda = mm.Platform.getPlatformByName("CUDA")
    ref = mm.Platform.getPlatformByName("Reference")
    ref_small = mm.Context(build(small, hbf_group=0), mm.VerletIntegrator(0.001), ref)
    section_single_point(small, cuda, ref_small)
    section_closed_loop(small, cuda, ref_small)
    ref_t = mm.Context(build(timing, hbf_group=0), mm.VerletIntegrator(0.001), ref)
    section_single_point(timing, cuda, ref_t)
    section_timing(small, cuda)
    section_timing(timing, cuda)
    print(f"failures: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"EXCEPTION: {exc}")
        sys.exit(1)
