"""MACE OpenMM 结果的参照与判据(openmm_dev_cueq,JAX_PLATFORMS=cpu)。
参照 ref64 = 本 JAX 实现 FP64 naive(check_layers.py 已证实与 mace torch FP64 逐层一致,能量差 5.8e-10 eV、力 1.4e-14 eV/Å);
基线 base = 本实现 FP32 naive;都在 OpenMM 读回的坐标上、暴力最小镜像对表上算。判据同 B1:
  |E − E64| ≤ 2·max(|E32 − E64|, noise_E)   max|F − F64| ≤ 2·max(max|F32 − F64|, noise_F)
noise_E = max(单点 3 Context 极差, 5 Context × 20 次实测极差);noise_F = 单点 3 Context 极差;闭环帧用单点噪声的最大值。
用法:mace_ref.py <extract_dir> <gpu.npz> <out.json>
"""
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mace_cueq  # noqa: E402

D, GPU, OUT = sys.argv[1:4]
g = np.load(GPU)
c = np.load("/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
sym = [str(s) for s in c["cubic/sym"]]
L = np.diag(np.asarray(g["box"], np.float64))  # nm
models = {k: mace_cueq.load({"dir": D, "dtype": dt, "conv": "naive", "sc": "naive"}, sym)
          for k, dt in (("ref64", "float64"), ("base32", "float32"))}
KJ = mace_cueq.EV_TO_KJMOL


def evaluate(model, x_nm):
    d = x_nm[None, :, :] - x_nm[:, None, :]
    d -= np.round(d / L) * L
    r = np.linalg.norm(d, axis=-1)
    i, j = np.nonzero((r < model.rcut_nm) & (r > 0))
    send, recv = jnp.asarray(i, jnp.int32), jnp.asarray(j, jnp.int32)
    Lj = jnp.asarray(L)

    def energy(x):  # nm -> kJ/mol,与适配器同一条路(vec 先在 float64 里算)
        v = (x[recv] - x[send]).astype(jnp.float64)
        v = v - jnp.round(v / Lj) * Lj
        e, _ = model.forward(send, recv, 10.0 * v, jnp.ones(len(i), bool))
        return model._e0_kj + e.astype(jnp.float64) * KJ

    e, grad = jax.jit(jax.value_and_grad(energy))(jnp.asarray(x_nm, jnp.float32 if model.dtype == jnp.float32 else jnp.float64))
    return float(e), -np.asarray(grad, np.float64), len(i) // 2


frames = []
for tag in ("cubic", "md"):
    E = [float(g[f"{tag}/E{k}"]) for k in range(3)]
    F = [np.asarray(g[f"{tag}/F{k}"]) for k in range(3)]
    sp = np.asarray(g[f"{tag}/spread_E"])
    frames.append({"tag": tag, "x": np.asarray(g[f"{tag}/x0"], np.float64), "E": E[0], "F": F[0],
                   "noise_E": max(max(E) - min(E), float(sp.max() - sp.min())),
                   "noise_F": float(np.max(np.ptp(np.stack(F), axis=0)))})
nE, nF = max(f["noise_E"] for f in frames), max(f["noise_F"] for f in frames)
for step in range(100, 501, 100):
    frames.append({"tag": f"loop{step}", "x": np.asarray(g[f"loop{step}/x"], np.float64), "E": float(g[f"loop{step}/E"]),
                   "F": np.asarray(g[f"loop{step}/F"]), "noise_E": nE, "noise_F": nF})
rows = []
for fr in frames:
    e64, f64, npairs = evaluate(models["ref64"], fr["x"])
    e32, f32, _ = evaluate(models["base32"], fr["x"])
    err_e, base_e = abs(fr["E"] - e64), abs(e32 - e64)
    err_f, base_f = float(np.abs(fr["F"] - f64).max()), float(np.abs(f32 - f64).max())
    ok_e, ok_f = err_e <= 2 * max(base_e, fr["noise_E"]), err_f <= 2 * max(base_f, fr["noise_F"])
    rows.append({"frame": fr["tag"], "pairs": npairs, "E": fr["E"], "E_ref64": e64, "err_E": err_e, "base_E": base_e,
                 "noise_E": fr["noise_E"], "err_F": err_f, "base_F": base_f, "noise_F": fr["noise_F"],
                 "max_abs_F_ref": float(np.abs(f64).max()), "pass_E": bool(ok_e), "pass_F": bool(ok_f)})
    print(f"{fr['tag']:>8} pairs {npairs}: E {fr['E']:.6f} ref {e64:.6f} err {err_e:.3e} (base {base_e:.3e}, noise "
          f"{fr['noise_E']:.3e}) {'ok' if ok_e else 'FAIL'}; F err {err_f:.3e} (base {base_f:.3e}, noise "
          f"{fr['noise_F']:.3e}, max|F| {np.abs(f64).max():.1f}) {'ok' if ok_f else 'FAIL'}", flush=True)
res = {"pass": all(r["pass_E"] and r["pass_F"] for r in rows) and not bool(g["jax_imported"]),
       "jax_imported_in_md_process": bool(g["jax_imported"]),
       "timing_ms_per_step": np.asarray(g["timing_ms_per_step"]).tolist(), "frames": rows}
Path(OUT).write_text(json.dumps(res, indent=1))
print("pass", res["pass"], flush=True)
