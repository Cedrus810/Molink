"""单臂正确性数据(fulda 5090;openmm_dev 的 180 副本;JAX 臂进程不 import jax)。
  单点:cubic / md 各 3 个 Context(mixed),记首个 Context 的创建耗时(torch 臂含 import torch / mace 与模型装载)
  能量噪声:cubic / md 各 5 个 Context × 20 次求值
  闭环:cubic 起,LangevinMiddle 300 K、1/ps、0.5 fs、种子 2026,500 步,每 100 步存坐标与力
参照与判据在 kasuga01 上用 experiments/2026-12-03_mace_jax/mace_ref.py(JAX FP64 naive)做。
用法:check_arm.py <arm: cueq|naive|torch|torch_cueq> <out.npz> [model_dir lib]
"""
import sys
import time

t_start = time.perf_counter()
import numpy as np  # noqa: E402
import openmm as mm  # noqa: E402
import openmm.unit as u  # noqa: E402

import arms  # noqa: E402

ARM, OUT = sys.argv[1], sys.argv[2]
MDIR, LIB = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else (None, None)
save = {"box": arms.BOX, "arm": ARM}
first = True
for tag, pos in arms.CONFS.items():
    for k in range(3):
        t = time.perf_counter()
        ctx = arms.context(ARM, mm.VerletIntegrator(0.0005), MDIR, LIB)
        t_ctx = time.perf_counter() - t
        ctx.setPositions(pos)
        t = time.perf_counter()
        e, f, x = arms.state(ctx)
        t_eval = time.perf_counter() - t
        if first:
            save["first_context_s"], save["first_eval_s"] = t_ctx, t_eval
            save["process_to_first_energy_s"] = time.perf_counter() - t_start
            first = False
        save[f"{tag}/E{k}"], save[f"{tag}/F{k}"], save[f"{tag}/x{k}"] = e, f, x
        print(f"single {tag} {k}: E {e:.6f} kJ/mol, max|F| {np.abs(f).max():.4g}, Context() {t_ctx:.2f} s, "
              f"first eval {t_eval:.2f} s", flush=True)
        del ctx
    vals = []
    for k in range(5):
        ctx = arms.context(ARM, mm.VerletIntegrator(0.0005), MDIR, LIB)
        ctx.setPositions(pos)
        vals += [arms.state(ctx, forces=False) for _ in range(20)]
        del ctx
    save[f"{tag}/spread_E"] = np.asarray(vals)
    print(f"spread {tag}: {len(set(vals))} distinct / {len(vals)}, range {max(vals) - min(vals):.3e} kJ/mol", flush=True)

integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.0005 * u.picoseconds)
integ.setRandomNumberSeed(2026)
ctx = arms.context(ARM, integ, MDIR, LIB)
ctx.setPositions(arms.CONFS["cubic"])
ctx.setVelocitiesToTemperature(300 * u.kelvin, 2026)
t = time.perf_counter()
for step in range(100, 501, 100):
    integ.step(100)
    e, f, x = arms.state(ctx)
    save[f"loop{step}/E"], save[f"loop{step}/F"], save[f"loop{step}/x"] = e, f, x
    print(f"loop {step}: E {e:.6f}, max|F| {np.abs(f).max():.4g}", flush=True)
save["loop_ms_per_step"] = (time.perf_counter() - t) / 500 * 1e3
save["jax_imported"] = "jax" in sys.modules
save["torch_imported"] = "torch" in sys.modules
print(f"loop {save['loop_ms_per_step']:.3f} ms/step (incl. 5 state reads); jax imported {save['jax_imported']}, "
      f"torch imported {save['torch_imported']}", flush=True)
np.savez(OUT, **save)
print("saved", OUT, flush=True)
