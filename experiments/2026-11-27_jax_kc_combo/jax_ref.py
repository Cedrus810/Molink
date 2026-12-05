"""A2 参照(JAX 组):对 check_groups.py 存下的每个构型算
  ref   = pair_mlp.reference(float64 坐标,暴力对表 + jax.grad;不经导出工具、不经 PJRT)
  cpu32 = 导出的同一函数在 CPU 上、float32 坐标(GPU 看到的就是 float32 坐标)
写法同 experiments/2026-11-25_jaxmlp_base/pair_mlp_ref.py(CPU;180 上 JAX_PLATFORMS=cpu,或 181)。
参数:pair_mlp.json 同 jaxmlp_base(指向 pair_mlp_params.npz);容量 46665 同 pair_cubic 导出。

用法: jax_ref.py <groups.npz> <pair_mlp.json> <ref_out.npz>
"""
import json
import sys

import numpy as np

import jax
jax.config.update("jax_enable_x64", True)
from molink.jaxmlp import export  # noqa: E402
from molink.jaxmlp.models import pair_mlp  # noqa: E402

PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
CAP = 46665  # pair_cubic 导出的容量(jaxmlp_base §3)

d = np.load(sys.argv[1], allow_pickle=True)
cfg = json.load(open(sys.argv[2]))
out_path = sys.argv[3]
sym = [str(x) for x in np.load(PHASEA + "/cfg.npz")["cubic/sym"]]
box = np.array(np.load(PHASEA + "/cfg.npz")["cubic/box"], float)
model = pair_mlp.load(cfg, sym)
fn, _ = export.make_fn(model, len(sym), CAP, True, None)
jfn = jax.jit(fn)


def refs(x):
    e_ref, f_ref = pair_mlp.reference(model, x, box)
    pairs = export.brute_pairs(x, box, model.rcut_nm)
    buf = np.zeros((CAP, 2), np.int32)
    buf[:len(pairs)] = pairs
    f32, e32, _ = jfn(x.astype(np.float32), buf, np.array([0, len(pairs), CAP], np.int32), box,
                      np.zeros((len(sym), 3), np.float32), np.zeros(1), np.zeros(1, np.int32))
    return e_ref, f_ref, float(e32[0]), np.asarray(f32, np.float64)


res = {}
for tag in ("initial", "md"):
    x = np.asarray(d[f"x_{tag}"], float)
    e_ref, f_ref, e32, f32 = refs(x)
    res[f"Eref_{tag}"], res[f"Fref_{tag}"] = e_ref, f_ref
    res[f"E32_{tag}"], res[f"F32_{tag}"] = e32, f32
    print(f"  {tag}: E_ref {e_ref:.8f} (cpu32 {e32:.8f})  max|F_ref| {np.abs(f_ref).max():.4g}", flush=True)
np.savez(out_path, **res)
print(f"wrote {out_path}", flush=True)
