"""pair_radial 等价性检查(2026-12-07):按 molink.jaxmlp.export.make_fn 的边表排列(每对 [d, -d],空槽补到 C2)
调 edge_energy,比较 pair_radial = false / "concat" / "index" 的能量与力(对 false 取差)。
用法:JAX_PLATFORMS=cpu|cuda check_pair.py <extract_dir> <dtype> <conv> <sc> <out.json>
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

D, DT, CONV, SC, OUT = sys.argv[1:6]
CAP2 = 15837  # 与 export.sh 的 --pair-capacity 相同
c = np.load("/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
sym = [str(s) for s in c["cubic/sym"]]
models = {k: mace_cueq.load({"dir": D, "dtype": DT, "conv": CONV, "sc": SC, "pair_radial": k}, sym)
          for k in (False, "concat", "index")}
result = {"dtype": DT, "conv": CONV, "sc": SC, "backend": jax.default_backend(), "configs": {}}
for tag in ("cubic", "md"):
    ref = np.load(f"{D}/ref_{tag}.npz")
    pos_nm, L_nm = ref["pos_A"] / 10.0, np.diag(ref["cell_A"]) / 10.0
    d = pos_nm[None, :, :] - pos_nm[:, None, :]
    d -= np.round(d / L_nm) * L_nm
    r = np.linalg.norm(d, axis=-1)
    i, j = np.nonzero(np.triu((r < models[False].rcut_nm) & (r > 0), 1))  # 中心 i、邻居 j
    npair = len(i)
    assert npair <= CAP2, npair
    ci = np.zeros(CAP2, np.int64); cj = np.zeros(CAP2, np.int64)
    ci[:npair], cj[:npair] = i, j
    m = jnp.asarray(np.arange(CAP2) < npair)
    ci, cj, Lj = jnp.asarray(ci), jnp.asarray(cj), jnp.asarray(L_nm)
    src, dst, mask = jnp.concatenate([cj, ci]), jnp.concatenate([ci, cj]), jnp.concatenate([m, m])

    row = {"n_pairs": int(npair)}
    out = {}
    for k, model in models.items():
        def energy(x, model=model):
            dd = x[cj] - x[ci]
            dd = dd - jnp.round(dd / Lj) * Lj
            return model.edge_energy(src, dst, jnp.concatenate([dd, -dd]), mask, None)

        e, g = jax.jit(jax.value_and_grad(energy))(jnp.asarray(pos_nm, jnp.float64))
        out[k] = (float(e), -np.asarray(g, np.float64))
    e0, f0 = out[False]
    row["energy_kJ_false"] = e0
    row["max_abs_F_false"] = float(np.abs(f0).max())
    for k in ("concat", "index"):
        row[f"dE_{k}"] = abs(out[k][0] - e0)
        row[f"max_dF_{k}"] = float(np.abs(out[k][1] - f0).max())
    result["configs"][tag] = row
    print(tag, json.dumps(row), flush=True)
json.dump(result, open(OUT, "w"), indent=1)
