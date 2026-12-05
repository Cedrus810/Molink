"""JAX MACE 与 mace torch(cueq 版,FP64)逐层对照 + 总能量、力对照(openmm_dev_cueq)。
边表用暴力最小镜像(盒长 15 Å > 2·r_max,镜像唯一),顺序与 mace 不同,只比节点量与总量。
用法:JAX_PLATFORMS=cpu|cuda check_layers.py <extract_dir> <dtype> <conv> <sc> <out.json>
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
c = np.load("/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
sym = [str(s) for s in c["cubic/sym"]]
model = mace_cueq.load({"dir": D, "dtype": DT, "conv": CONV, "sc": SC}, sym)
result = {"dtype": DT, "conv": CONV, "sc": SC, "backend": jax.default_backend(), "configs": {}}
for tag in ("cubic", "md"):
    ref = np.load(f"{D}/ref_{tag}.npz")
    pos, cell = ref["pos_A"], ref["cell_A"]
    L = np.diag(cell)
    d = pos[None, :, :] - pos[:, None, :]
    d -= np.round(d / L) * L
    r = np.linalg.norm(d, axis=-1)
    i, j = np.nonzero((r < model.r_max) & (r > 0))  # 有向:sender i、receiver j
    send, recv = jnp.asarray(i, jnp.int32), jnp.asarray(j, jnp.int32)
    mask = jnp.ones(len(i), bool)
    Lj = jnp.asarray(L)

    def energy(x):
        v = x[recv] - x[send]
        v = v - jnp.round(v / Lj) * Lj
        e, mid = model.forward(send, recv, v, mask)
        return e, mid

    (e_int, mid), g = jax.jit(jax.value_and_grad(energy, has_aux=True))(jnp.asarray(pos, model.dtype))
    e_tot = float(model._e0_kj / mace_cueq.EV_TO_KJMOL) + float(e_int)
    layers = {}
    for name, key in (("node_embedding", "node_embedding.out"), ("int0.out0", "int0.out0"), ("prod0", "prod0.out"),
                      ("int1.out0", "int1.out0"), ("int1.out1", "int1.out1"), ("prod1", "prod1.out"),
                      ("readout0", "readout0.out"), ("readout1", "readout1.out")):
        a = np.asarray(mid[name], np.float64)
        b = ref[f"mid/{key}"].reshape(a.shape[0], -1)
        layers[name] = {"max_abs_diff": float(np.abs(a - b).max()), "max_abs_ref": float(np.abs(b).max())}
    f = -np.asarray(g, np.float64)
    row = {"n_edges": int(len(i)), "n_edges_mace": int(ref["mid/edge_index"].shape[1]),
           "energy_eV": e_tot, "energy_ref_eV": float(ref["energy_e3nn"]), "dE_eV": abs(e_tot - float(ref["energy_e3nn"])),
           "max_dF_eVA": float(np.abs(f - ref["forces_e3nn"]).max()), "max_abs_F_ref": float(np.abs(ref["forces_e3nn"]).max()),
           "layers": layers}
    result["configs"][tag] = row
    print(tag, json.dumps({k: v for k, v in row.items() if k != "layers"}), flush=True)
    for name, v in layers.items():
        print(f"   {name:15s} max|diff| {v['max_abs_diff']:.3e}  (max|ref| {v['max_abs_ref']:.3e})", flush=True)
json.dump(result, open(OUT, "w"), indent=1)
