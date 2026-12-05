"""MACE torch 模型 -> JAX 移植所需的一切(openmm_dev,CPU,FP64,只读使用;用户 2026-12-03:"来的 /home/ruigengji/MLP/mace里面 你找一个试试吧")。

1. 用 mace 自带转换器(mace.cli.convert_e3nn_cueq.run,layout = ir_mul)得到 cueq 版 torch 模型;
2. 导出每个 cuet 模块实际用的 cue.SegmentedPolynomial(pickle;只含数值,不依赖 O3_e3nn 群类)与权重(npz),
   以及超参数、e3nn normalize2mom 激活常数(config.json);
3. 参照:water306 cubic / md 两构型,原版 e3nn 模型与 cueq 版模型各算能量、力(eV、eV/Å),先确认转换无损;
4. cueq 版各层中间输出与 mace 自己的边表(edge_index、shifts),供 JAX 逐层对照。
用法:extract_mace.py <model> <out_dir>
"""
import json
import os
import pickle
import sys

import numpy as np
import torch

MODEL, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
torch.set_default_dtype(torch.float64)
PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"

import ase  # noqa: E402
from mace.calculators import MACECalculator  # noqa: E402
from mace.cli.convert_e3nn_cueq import run as to_cueq  # noqa: E402

src = torch.load(MODEL, map_location="cpu", weights_only=False).double().eval()
cm = to_cueq(src, return_model=True, layout="ir_mul", device="cpu").double().eval()

polys, weights, cfg = {}, {}, {}


def lin(name, mod):
    polys[name] = mod.f._polynomial_orig
    weights[name] = mod.weight.detach().numpy().reshape(-1)


def act_const(act):
    x = torch.linspace(-3, 3, 13, dtype=torch.float64)
    if hasattr(act, "irreps_in"):  # e3nn nn.Activation:最后一维要等于 irreps 维数,逐通道同一函数
        y = act(x[:, None].repeat(1, act.irreps_in.dim))[:, 0]
    else:
        y = act(x)
    s = torch.nn.functional.silu(x)
    c = (y[s.abs() > 1e-3] / s[s.abs() > 1e-3])
    assert torch.allclose(c, c[0]), "activation is not a scaled silu"
    return float(c[0])


types = {}
lin("node_embedding", cm.node_embedding.linear)
types["spherical_harmonics"] = type(cm.spherical_harmonics).__module__ + "." + type(cm.spherical_harmonics).__name__
cfg["sh"] = {"lmax": int(cm.spherical_harmonics._lmax), "normalize": bool(cm.spherical_harmonics.normalize),
             "normalization": cm.spherical_harmonics.normalization}
rb = cm.radial_embedding
cfg["radial"] = {"bessel_weights": rb.bessel_fn.bessel_weights.tolist(), "prefactor": float(rb.bessel_fn.prefactor),
                 "r_max": float(rb.bessel_fn.r_max), "p": float(rb.cutoff_fn.p),
                 "type": type(rb.bessel_fn).__name__, "has_distance_transform": hasattr(rb, "distance_transform"),
                 "apply_cutoff": bool(getattr(rb, "apply_cutoff", True))}
cfg["atomic_numbers"] = cm.atomic_numbers.tolist()
cfg["atomic_energies_eV"] = cm.atomic_energies_fn.atomic_energies.detach().reshape(-1).tolist()
cfg["scale"] = float(cm.scale_shift.scale)
cfg["shift"] = float(cm.scale_shift.shift)
cfg["r_max"] = float(cm.r_max)
cfg["interactions"] = []
for i, (inter, prod) in enumerate(zip(cm.interactions, cm.products)):
    k = f"int{i}"
    types[k] = type(inter).__name__
    lin(f"{k}.linear_up", inter.linear_up)
    types[f"{k}.conv_tp"] = type(inter.conv_tp).__name__
    polys[f"{k}.conv_tp"] = inter.conv_tp.f._polynomial_orig
    layers = []
    for j, layer in enumerate(inter.conv_tp_weights):
        weights[f"{k}.fc{j}"] = layer.weight.detach().numpy()
        layers.append({"h_in": layer.h_in, "var_in": float(layer.var_in), "var_out": float(layer.var_out),
                       "act": None if layer.act is None else act_const(layer.act)})
    lin(f"{k}.linear", inter.linear)
    lin(f"{k}.skip_tp", inter.skip_tp)
    sc = prod.symmetric_contractions
    types[f"prod{i}.sc"] = type(sc).__name__
    w = sc.weight.detach()
    if sc.projection is not None:
        w = torch.einsum("zau,ab->zbu", w, sc.projection)
    weights[f"prod{i}.sc"] = w.flatten(1).numpy()
    polys[f"prod{i}.sc"] = sc.f._polynomial_orig
    lin(f"prod{i}.linear", prod.linear)
    cfg["interactions"].append({"type": type(inter).__name__, "avg_num_neighbors": float(inter.avg_num_neighbors),
                                "fc": layers, "use_sc": bool(prod.use_sc)})
for i, ro in enumerate(cm.readouts):
    types[f"readout{i}"] = type(ro).__name__
    if hasattr(ro, "linear_1"):
        lin(f"readout{i}.linear_1", ro.linear_1)
        lin(f"readout{i}.linear_2", ro.linear_2)
        cfg[f"readout{i}_act"] = act_const(ro.non_linearity)
    else:
        lin(f"readout{i}.linear", ro.linear)
cfg["types"] = types
cfg["poly_io"] = {n: {"inputs": [o.size for o in p.inputs], "outputs": [o.size for o in p.outputs]}
                  for n, p in polys.items()}
with open(os.path.join(OUT, "polys.pkl"), "wb") as f:
    pickle.dump(polys, f)
np.savez(os.path.join(OUT, "weights.npz"), **weights)
json.dump(cfg, open(os.path.join(OUT, "config.json"), "w"), indent=1)
print("modules:", json.dumps(types, indent=1), flush=True)

# --- 参照与中间量 ---
c = np.load(os.path.join(PHASEA, "cfg.npz"))
o = np.load(os.path.join(PHASEA, "omm.npz"))
sym = [str(s) for s in c["cubic/sym"]]
cell = np.asarray(c["cubic/box"], np.float64) * 10.0  # nm -> Å
confs = {"cubic": np.asarray(c["cubic/pos"], np.float64) * 10.0, "md": np.asarray(o["md/pos"], np.float64) * 10.0}

calc_src = MACECalculator(models=src, device="cpu", default_dtype="float64")
calc_cm = MACECalculator(models=cm, device="cpu", default_dtype="float64")

captured = {}


def hook(name):
    def f(mod, args, kwargs, out):
        if isinstance(out, tuple):
            for j, t in enumerate(out):
                if t is not None:
                    captured[f"{name}.out{j}"] = t.detach().numpy().copy()
        else:
            captured[f"{name}.out"] = out.detach().numpy().copy()
        if "edge_index" in kwargs:
            captured["edge_index"] = kwargs["edge_index"].numpy().copy()
    return f


hmods = {"node_embedding": cm.node_embedding, "sh": cm.spherical_harmonics, "radial": cm.radial_embedding}
for i in range(len(cm.interactions)):
    hmods[f"int{i}"] = cm.interactions[i]
    hmods[f"prod{i}"] = cm.products[i]
for i in range(len(cm.readouts)):
    hmods[f"readout{i}"] = cm.readouts[i]
handles = [m.register_forward_hook(hook(n), with_kwargs=True) for n, m in hmods.items()]

summary = {}
for tag, pos in confs.items():
    atoms = ase.Atoms(symbols=sym, positions=pos, cell=cell, pbc=True)
    atoms.calc = calc_src
    e_src, f_src = atoms.get_potential_energy(), atoms.get_forces()
    captured.clear()
    atoms.calc = calc_cm
    e_cm, f_cm = atoms.get_potential_energy(), atoms.get_forces()
    np.savez(os.path.join(OUT, f"ref_{tag}.npz"), pos_A=pos, cell_A=cell, energy_e3nn=e_src, forces_e3nn=f_src,
             energy_cueq=e_cm, forces_cueq=f_cm, **{f"mid/{k}": v for k, v in captured.items()})
    summary[tag] = {"energy_e3nn_eV": e_src, "energy_cueq_eV": e_cm, "dE": abs(e_src - e_cm),
                    "max_dF": float(np.abs(f_src - f_cm).max()), "max_abs_F": float(np.abs(f_src).max()),
                    "n_edges": int(captured["edge_index"].shape[1])}
    print(tag, summary[tag], flush=True)
for h in handles:
    h.remove()
json.dump(summary, open(os.path.join(OUT, "ref_summary.json"), "w"), indent=1)
