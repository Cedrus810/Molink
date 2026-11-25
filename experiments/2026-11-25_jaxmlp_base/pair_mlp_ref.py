"""任务 2 第 5 步 B 段(CPU,有 jax):对 pair_mlp_gpu.py 存下的每个构型(OpenMM 读回的坐标)算
  ref   = pair_mlp.reference(float64 坐标,暴力对表 + jax.grad;不经导出工具、不经 PJRT)
  cpu32 = 导出的同一函数在 CPU 上、float32 坐标(GPU 看到的就是 float32 坐标)
判据(与 test_jax_dpa4_openmm.py 的 single 同一写法;Claude 拟定):
  |E_gpu − E_ref| ≤ 2·max(|E_cpu32 − E_ref|, N_E),max|F_gpu − F_ref| ≤ 2·max(max|F_cpu32 − F_ref|, N_F);
  N = 单点 3 个 Context 两两差的最大值(闭环用同一构型族 cubic 的 N)。
用法:pair_mlp_ref.py <gpu.npz> <pair_mlp.json>
"""
import json
import sys

import numpy as np

import jax
jax.config.update("jax_enable_x64", True)
from molink.jaxmlp import export  # noqa: E402
from molink.jaxmlp.models import pair_mlp  # noqa: E402

d = np.load(sys.argv[1])
cfg = json.load(open(sys.argv[2]))
box = d["box"]
PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
sym = [str(x) for x in np.load(PHASEA + "/cfg.npz")["cubic/sym"]]
model = pair_mlp.load(cfg, sym)
CAP = 46665
fn, _ = export.make_fn(model, len(sym), CAP, True, None)
jfn = jax.jit(fn)
fails = 0


def refs(x):
    e_ref, f_ref = pair_mlp.reference(model, x, box)
    pairs = export.brute_pairs(x, box, model.rcut_nm)
    buf = np.zeros((CAP, 2), np.int32)
    buf[:len(pairs)] = pairs
    f32, e32, _ = jfn(x.astype(np.float32), buf, np.array([0, len(pairs), CAP], np.int32), box,
                      np.zeros((len(sym), 3), np.float32), np.zeros(1), np.zeros(1, np.int32))
    return e_ref, f_ref, float(e32[0]), np.asarray(f32, np.float64)


def judge(label, e_gpu, f_gpu, x, ne, nf):
    global fails
    e_ref, f_ref, e32, f32 = refs(x)
    de, df = abs(e_gpu - e_ref), float(np.abs(f_gpu - f_ref).max())
    de32, df32 = abs(e32 - e_ref), float(np.abs(f32 - f_ref).max())
    ok = de <= 2 * max(de32, ne) and df <= 2 * max(df32, nf)
    fails += 0 if ok else 1
    print(f"  {label}: E ref {e_ref:.8f}; GPU-ref |dE| {de:.3g} max|dF| {df:.3g} | cpu32-ref {de32:.3g} / {df32:.3g} | "
          f"noise {ne:.3g} / {nf:.3g} | max|F| {np.abs(f_ref).max():.4g} -> {'PASS' if ok else 'FAIL'}", flush=True)


noise = {}
print("[single]")
for tag in ("cubic", "md"):
    es = [float(d[f"{tag}/E{k}"]) for k in range(3)]
    fs = [d[f"{tag}/F{k}"] for k in range(3)]
    ne = max(abs(es[a] - es[b]) for a in range(3) for b in range(a + 1, 3))
    nf = max(float(np.abs(fs[a] - fs[b]).max()) for a in range(3) for b in range(a + 1, 3))
    noise[tag] = (ne, nf)
    x = d[f"{tag}/x0"]
    if not all(np.array_equal(x, d[f"{tag}/x{k}"]) for k in range(3)):
        print(f"  note: {tag} read-back positions differ between contexts")
    judge(f"{tag} (context 0)", es[0], fs[0], x, ne, nf)
print("[closed loop, every 100 steps]")
for step in range(100, 501, 100):
    judge(f"step {step}", float(d[f"loop{step}/E"]), d[f"loop{step}/F"], d[f"loop{step}/x"], *noise["cubic"])
print(f"failures: {fails}")
sys.exit(1 if fails else 0)
