"""fulda 三臂正确性判定(kasuga01,openmm_dev_cueq,JAX_PLATFORMS=cpu)。
参照 ref64 = JAX FP64 naive(已证实与 mace torch FP64 逐层一致),基线 base32 = JAX FP32 naive,都在各臂 OpenMM 读回的坐标上算。
判据同 B1:|E − E64| ≤ 2·max(|E32 − E64|, noise_E),max|F − F64| ≤ 2·max(max|F32 − F64|, noise_F);
noise_E = max(3 Context 极差, 5 Context × 20 次实测极差),noise_F = 3 Context 极差;闭环帧用单点噪声最大值。
torch 臂:openmm-ml 输出相互作用能、eV→kJ/mol 用 96.4853;先换成 96.48533212331002,能量再在 FP64 里加回 E0。
用法:fulda_ref.py <extract_dir> <check_<arm>.npz> <out.json>
"""
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, "/home/ruigengji/molink/experiments/2026-12-03_mace_jax")
import mace_cueq  # noqa: E402

D, GPU, OUT = sys.argv[1:4]
g = np.load(GPU)
arm = str(g["arm"])
c = np.load("/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
sym = [str(s) for s in c["cubic/sym"]]
L = np.diag(np.asarray(g["box"], np.float64))
models = {k: mace_cueq.load({"dir": D, "dtype": dt, "conv": "naive", "sc": "naive"}, sym)
          for k, dt in (("ref64", "float64"), ("base32", "float32"))}
KJ = mace_cueq.EV_TO_KJMOL
E0 = models["ref64"]._e0_kj
TORCH = arm.startswith("torch")
SCALE = KJ / 96.4853 if TORCH else 1.0


def fix_e(e):
    return e * SCALE + E0 if TORCH else e


def evaluate(model, x_nm):
    d = x_nm[None, :, :] - x_nm[:, None, :]
    d -= np.round(d / L) * L
    r = np.linalg.norm(d, axis=-1)
    i, j = np.nonzero((r < model.rcut_nm) & (r > 0))
    send, recv = jnp.asarray(i, jnp.int32), jnp.asarray(j, jnp.int32)
    Lj = jnp.asarray(L)

    def energy(x):
        v = (x[recv] - x[send]).astype(jnp.float64)
        v = v - jnp.round(v / Lj) * Lj
        e, _ = model.forward(send, recv, 10.0 * v, jnp.ones(len(i), bool))
        return model._e0_kj + e.astype(jnp.float64) * KJ

    dt = jnp.float32 if model.dtype == jnp.float32 else jnp.float64
    e, grad = jax.jit(jax.value_and_grad(energy))(jnp.asarray(x_nm, dt))
    return float(e), -np.asarray(grad, np.float64), len(i) // 2


frames = []
for tag in ("cubic", "md"):
    E = [fix_e(float(g[f"{tag}/E{k}"])) for k in range(3)]
    F = [np.asarray(g[f"{tag}/F{k}"]) * SCALE for k in range(3)]
    sp = np.asarray(g[f"{tag}/spread_E"]) * SCALE
    frames.append({"tag": tag, "x": np.asarray(g[f"{tag}/x0"], np.float64), "E": E[0], "F": F[0],
                   "noise_E": max(max(E) - min(E), float(sp.max() - sp.min())),
                   "noise_F": float(np.max(np.ptp(np.stack(F), axis=0)))})
nE, nF = max(f["noise_E"] for f in frames), max(f["noise_F"] for f in frames)
for step in range(100, 501, 100):
    frames.append({"tag": f"loop{step}", "x": np.asarray(g[f"loop{step}/x"], np.float64),
                   "E": fix_e(float(g[f"loop{step}/E"])), "F": np.asarray(g[f"loop{step}/F"]) * SCALE,
                   "noise_E": nE, "noise_F": nF})
rows = []
for fr in frames:
    e64, f64, npairs = evaluate(models["ref64"], fr["x"])
    e32, f32, _ = evaluate(models["base32"], fr["x"])
    err_e, base_e = abs(fr["E"] - e64), abs(e32 - e64)
    err_f, base_f = float(np.abs(fr["F"] - f64).max()), float(np.abs(f32 - f64).max())
    ok_e, ok_f = err_e <= 2 * max(base_e, fr["noise_E"]), err_f <= 2 * max(base_f, fr["noise_F"])
    rows.append({"frame": fr["tag"], "pairs": npairs, "E": fr["E"], "E_ref64": e64, "err_E": err_e, "base_E": base_e,
                 "noise_E": fr["noise_E"], "err_F": err_f, "base_F": base_f, "noise_F": fr["noise_F"],
                 "pass_E": bool(ok_e), "pass_F": bool(ok_f)})
    print(f"{arm:>6} {fr['tag']:>8} pairs {npairs}: E err {err_e:.3e} (base {base_e:.3e}, noise {fr['noise_E']:.3e}) "
          f"{'ok' if ok_e else 'FAIL'}; F err {err_f:.3e} (base {base_f:.3e}, noise {fr['noise_F']:.3e}) "
          f"{'ok' if ok_f else 'FAIL'}", flush=True)
res = {"arm": arm, "pass": all(r["pass_E"] and r["pass_F"] for r in rows),
       "jax_imported_in_md_process": bool(g["jax_imported"]), "torch_imported": bool(g["torch_imported"]),
       "first_context_s": float(g["first_context_s"]), "first_eval_s": float(g["first_eval_s"]),
       "process_to_first_energy_s": float(g["process_to_first_energy_s"]),
       "loop_ms_per_step": float(g["loop_ms_per_step"]), "frames": rows}
Path(OUT).write_text(json.dumps(res, indent=1))
print(f"{arm} pass {res['pass']}; first Context {res['first_context_s']:.1f} s, process start -> first energy "
      f"{res['process_to_first_energy_s']:.1f} s; jax imported {res['jax_imported_in_md_process']}, "
      f"torch imported {res['torch_imported']}", flush=True)
