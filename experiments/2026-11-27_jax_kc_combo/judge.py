"""A2 / A3.1 判定(纯 numpy,不需 GPU/jax)。

判据(计划 §A2;bias 组判据用户 2026-11-20 同意过,md_force_region §2):
  JAX 组   |E1 − Eref| ≤ 2·max(|E32 − Eref|, N),力同理;N = 3 个 Context 两两差的最大值。
  bias 组  |dE| ≤ √3·δx·Σ‖F_i‖(δx = 2⁻²⁴·max|x|);max|dF| ≤ 2 × max|F_mixed − F_double|。
  组间求和 |全部组 − Σ各组| ≤ 2 × 重复求值噪声(≥5 次,取两两差最大)。
  融合对不融合:两份 npz 的 group 2 互比,同 bias 组判据(上界/噪声用参照 npz 的)。
  改参数   同 bias 组判据(kd0 ×3 后);group 1 与改参前差 ≤ 2 × N(JAX 自身噪声)。
用法: judge.py groups_fused.npz jaxref.npz [groups_unfused.npz]
"""
import sys

import numpy as np

d = np.load(sys.argv[1], allow_pickle=True)
r = np.load(sys.argv[2])
fails = 0


def line(label, val, bound, unit=""):
    global fails
    ok = val <= bound
    fails += 0 if ok else 1
    print(f"  {label}: {val:.3g} <= {bound:.3g}{unit} -> {'PASS' if ok else 'FAIL'}", flush=True)


def pairwise(arrs):
    return max(float(np.abs(a - b).max()) for i, a in enumerate(arrs) for b in arrs[i + 1:])


mode = str(d["mode"].item()) if isinstance(d["mode"], np.ndarray) else str(d["mode"])
print(f"[judge] mode={mode} K={int(d['K'])}")
for tag in ("initial", "md"):
    x = np.asarray(d[f"x_{tag}"], float)
    # 1) JAX 组
    e1s = [float(d[f"E1_{tag}_{k}"]) for k in range(3)]
    f1s = [np.asarray(d[f"F1_{tag}_{k}"], float) for k in range(3)]
    ne, nf = pairwise(e1s), pairwise(f1s)
    de = abs(e1s[0] - float(r[f"Eref_{tag}"]))
    df = float(np.abs(f1s[0] - np.asarray(r[f"Fref_{tag}"], float)).max())
    de32 = abs(float(r[f"E32_{tag}"]) - float(r[f"Eref_{tag}"]))
    df32 = float(np.abs(np.asarray(r[f"F32_{tag}"], float) - np.asarray(r[f"Fref_{tag}"], float)).max())
    line(f"[{tag}] JAX E", de, 2 * max(de32, ne))
    line(f"[{tag}] JAX F", df, 2 * max(df32, nf))
    # 2) 组间求和
    reps_e = [float(v) for v in np.asarray(d[f"Eall_rep_{tag}"], float)]
    reps_f = [np.asarray(v, float) for v in np.asarray(d[f"Fall_rep_{tag}"], float)]
    noise_e, noise_f = pairwise(reps_e), pairwise(reps_f)
    import json as _json
    gs = [int(g) for g in _json.loads(d["groups_present"].item())]
    se = sum(float(d[f"eg{g}_{tag}"]) for g in gs)
    sf = sum(np.asarray(d[f"fg{g}_{tag}"], float) for g in gs)
    line(f"[{tag}] 组间求和 E", abs(reps_e[0] - se), 2 * noise_e)
    line(f"[{tag}] 组间求和 F", float(np.abs(reps_f[0] - sf).max()), 2 * noise_f)
    # 3) bias 组(对原生 double)
    if mode != "none":
        e2, f2 = float(d[f"E2_{tag}"]), np.asarray(d[f"F2_{tag}"], float)
        e2d, f2d = float(d[f"E2d_{tag}"]), np.asarray(d[f"F2d_{tag}"], float)
        f2m = np.asarray(d[f"F2m_{tag}"], float)
        bound_e = np.sqrt(3.0) * 2.0 ** -24 * float(np.abs(x).max()) * float(np.linalg.norm(f2d, axis=1).sum())
        line(f"[{tag}] bias E", abs(e2 - e2d), bound_e)
        line(f"[{tag}] bias F", float(np.abs(f2 - f2d).max()), 2 * float(np.abs(f2m - f2d).max()))
# 4) 改参数(A3.1;none 臂没有这项,npz 里没有 param_name 就跳过)
if "param_name" not in d.files:
    print("  [param] 该臂无 bias 参数,跳过")
else:
    g = str(d["param_name"].item()) if isinstance(d["param_name"], np.ndarray) else str(d["param_name"])
    e1a, e1b = float(d["E1_md_0"]), float(d["E1_param"])
    f1a = np.asarray(d["F1_md_0"], float)
    f1b = np.asarray(d["F1_param"], float)
    ne = pairwise([float(d[f"E1_md_{k}"]) for k in range(3)])
    nf = pairwise([np.asarray(d[f"F1_md_{k}"], float) for k in range(3)])
    line(f"[param {g}×3] group1 E 差", abs(e1b - e1a), 2 * max(ne, 1e-12))
    line(f"[param {g}×3] group1 F 差", float(np.abs(f1b - f1a).max()), 2 * max(nf, 1e-12))
    x = np.asarray(d["x_md"], float)
    f2d = np.asarray(d["F2d_param"], float)
    bound_e = np.sqrt(3.0) * 2.0 ** -24 * float(np.abs(x).max()) * float(np.linalg.norm(f2d, axis=1).sum())
    line(f"[param] bias E vs 原生double(新k)", abs(float(d["E2_param"]) - float(d["E2d_param"])), bound_e)
    line(f"[param] bias F vs 原生double(新k)",
         float(np.abs(np.asarray(d["F2_param"], float) - f2d).max()),
         2 * float(np.abs(np.asarray(d["F2m_param"], float) - f2d).max()))
    de_k = abs(float(d["E2_param"]) - float(d["E2_md"]))
    print(f"  [param] 改参使 group 2 能量变化 {de_k:.6g}(应显著非 0)")
    if de_k <= 1e-9:
        fails += 1
        print("    -> FAIL(setParameter 没有生效)")
# 5) 融合 vs 不融合(可选)
if len(sys.argv) > 3:
    o = np.load(sys.argv[3], allow_pickle=True)
    for tag in ("initial", "md"):
        f2d = np.asarray(d[f"F2d_{tag}"], float)
        x = np.asarray(d[f"x_{tag}"], float)
        bound_e = np.sqrt(3.0) * 2.0 ** -24 * float(np.abs(x).max()) * float(np.linalg.norm(f2d, axis=1).sum())
        line(f"[fused-unfused {tag}] E", abs(float(d[f"E2_{tag}"]) - float(o[f"E2_{tag}"])), bound_e)
        line(f"[fused-unfused {tag}] F",
             float(np.abs(np.asarray(d[f"F2_{tag}"], float) - np.asarray(o[f"F2_{tag}"], float)).max()),
             2 * float(np.abs(np.asarray(d[f"F2m_{tag}"], float) - f2d).max()))
print(f"failures: {fails}")
sys.exit(1 if fails else 0)
