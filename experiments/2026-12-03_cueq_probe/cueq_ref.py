"""B2-5 参照与判据(openmm_dev_cueq,JAX_PLATFORMS=cpu):对 cueq_gpu.py 存下的 OpenMM 读回坐标,
用同一模型的 naive FP64(参照)与 naive FP32(基线)、暴力对表算能量和力,按 B1 判据判 OpenMM 里 cueq 的结果:
  |E_gpu − E64| ≤ 2·max(|E32 − E64|, noise_E)   max|F_gpu − F64| ≤ 2·max(max|F32 − F64|, noise_F)
noise = 同一构型 3 个 Context 的极差;闭环帧没有重复样本,用单点噪声的最大值。
可选第 4 个参数 spread.json(cueq_energy_spread.py 的输出,同坐标 5 Context × 20 次):能量噪声取 max(上述, 实测极差)。
  2026-12-03 实测:3 个 Context 估的能量噪声为 0,但 100 次求值有 1–2 个 FP32 ulp 的抖动(b2_5/spread/)。
用法:cueq_ref.py <gpu.npz> <probe.json> <out.json> [spread.json ...]
"""
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cueq_probe_model as cpm  # noqa: E402
from molink.jaxmlp.export import brute_pairs  # noqa: E402

jax.config.update("jax_enable_x64", True)
GPU, CFG, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SPREAD_E = max([0.0] + [max(v["spread"] for k, v in json.load(open(p)).items() if isinstance(v, dict))
                     for p in sys.argv[4:]])
g = np.load(GPU)
box = np.asarray(g["box"], np.float64)
cfg = json.load(open(CFG))
c = np.load("/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
sym = [str(s) for s in c["cubic/sym"]]
models = {name: cpm.load({**cfg, "method": "naive", "dtype": dt}, sym) for name, dt in (("ref64", "float64"),
                                                                                       ("naive32", "float32"))}


def evaluate(model, x):
    pairs = brute_pairs(x, box, model.rcut_nm)
    i, j = jnp.asarray(pairs[:, 0], jnp.int64), jnp.asarray(pairs[:, 1], jnp.int64)
    B = jnp.asarray(box)

    def energy(pos):
        d = (pos[j] - pos[i]).astype(jnp.float64)  # 同导出工具:邻居 j − 中心 i,最小镜像
        f = d @ jnp.linalg.inv(B)
        d = (f - jnp.round(f)) @ B
        src, dst = jnp.concatenate([j, i]), jnp.concatenate([i, j])
        return model.edge_energy(src, dst, jnp.concatenate([d, -d]), jnp.ones(2 * len(pairs), bool), None)

    pos = jnp.asarray(x, model.dtype)
    e, grad = jax.jit(jax.value_and_grad(energy))(pos)
    return float(e), -np.asarray(grad, np.float64), len(pairs)


frames = []
for tag in ("cubic", "md"):
    E = [float(g[f"{tag}/E{k}"]) for k in range(3)]
    F = [np.asarray(g[f"{tag}/F{k}"]) for k in range(3)]
    frames.append({"tag": tag, "x": np.asarray(g[f"{tag}/x0"], np.float64), "E": E[0], "F": F[0],
                   "noise_E": max(E) - min(E), "noise_F": float(np.max(np.ptp(np.stack(F), axis=0)))})
for f in frames:
    f["noise_E"] = max(f["noise_E"], SPREAD_E)
single_noise_E = max(f["noise_E"] for f in frames)
single_noise_F = max(f["noise_F"] for f in frames)
for step in range(100, 501, 100):
    frames.append({"tag": f"loop{step}", "x": np.asarray(g[f"loop{step}/x"], np.float64), "E": float(g[f"loop{step}/E"]),
                   "F": np.asarray(g[f"loop{step}/F"]), "noise_E": single_noise_E, "noise_F": single_noise_F})

rows = []
for fr in frames:
    e64, f64, npairs = evaluate(models["ref64"], fr["x"])
    e32, f32, _ = evaluate(models["naive32"], fr["x"])
    err_e, base_e = abs(fr["E"] - e64), abs(e32 - e64)
    err_f, base_f = float(np.abs(fr["F"] - f64).max()), float(np.abs(f32 - f64).max())
    ok_e = err_e <= 2 * max(base_e, fr["noise_E"])
    ok_f = err_f <= 2 * max(base_f, fr["noise_F"])
    rows.append({"frame": fr["tag"], "pairs": npairs, "E_gpu": fr["E"], "E_ref64": e64, "err_E": err_e, "base_E": base_e,
                 "noise_E": fr["noise_E"], "err_F": err_f, "base_F": base_f, "noise_F": fr["noise_F"],
                 "max_abs_F_ref": float(np.abs(f64).max()), "pass_E": ok_e, "pass_F": ok_f})
    print(f"{fr['tag']:>8} pairs {npairs}: E {fr['E']:.8f} ref {e64:.8f} err {err_e:.3e} (base {base_e:.3e}, "
          f"noise {fr['noise_E']:.3e}) {'ok' if ok_e else 'FAIL'}; F err {err_f:.3e} (base {base_f:.3e}, "
          f"noise {fr['noise_F']:.3e}) {'ok' if ok_f else 'FAIL'}", flush=True)
result = {"energy_spread_files": sys.argv[4:], "energy_spread": SPREAD_E, "pass": all(r["pass_E"] and r["pass_F"] for r in rows) and not bool(g["jax_imported"]),
          "jax_imported_in_md_process": bool(g["jax_imported"]), "frames": rows}
Path(OUT).write_text(json.dumps(result, indent=1))
print("pass", result["pass"], flush=True)
