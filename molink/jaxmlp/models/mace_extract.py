"""mace-torch 模型 -> molink.jaxmlp.models.mace 需要的三个文件(CPU,FP64;在装了 mace-torch 的环境里跑,例如 openmm_dev)。
由 experiments/2026-12-03_mace_jax/extract_mace.py 整理(2026-12-22,D2;提取部分逐行相同,去掉了写死的参照体系和逐层中间量)。

1. 用 mace 自带转换器(mace.cli.convert_e3nn_cueq.run,layout = ir_mul)得到 cueq 版 torch 模型;
2. 导出每个 cuet 模块实际用的 cue.SegmentedPolynomial(polys.pkl)、权重(weights.npz)、超参数与激活常数(config.json);
3. 给了 --cfg / --case 时:原版 e3nn 与 cueq 版在这个构型上的能量、力之差写进 convert_check.json,确认转换无损。
用法:python -m molink.jaxmlp.models.mace_extract MODEL OUT_DIR [--cfg cfg.npz --case cubic](pos、box 单位 nm)
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np


def extract(model_path: str, out_dir: str):
    """写三个文件;返回 (原版模型, cueq 版模型)。"""
    import torch
    from mace.cli.convert_e3nn_cueq import run as to_cueq
    torch.set_default_dtype(torch.float64)
    os.makedirs(out_dir, exist_ok=True)
    src = torch.load(model_path, map_location="cpu", weights_only=False).double().eval()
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
    with open(os.path.join(out_dir, "polys.pkl"), "wb") as f:
        pickle.dump(polys, f)
    np.savez(os.path.join(out_dir, "weights.npz"), **weights)
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=1)
    return src, cm


def convert_check(src, cm, out_dir: str, cfg: str, case: str) -> dict:
    import ase
    from mace.calculators import MACECalculator
    c = np.load(cfg)
    atoms = ase.Atoms(symbols=[str(s) for s in c[f"{case}/sym"]], positions=np.asarray(c[f"{case}/pos"], np.float64) * 10.0,
                      cell=np.asarray(c[f"{case}/box"], np.float64) * 10.0, pbc=bool(c[f"{case}/periodic"]))
    r = []
    for m in (src, cm):
        atoms.calc = MACECalculator(models=m, device="cpu", default_dtype="float64")
        r.append((atoms.get_potential_energy(), atoms.get_forces()))
    out = {"case": case, "energy_e3nn_eV": r[0][0], "energy_cueq_eV": r[1][0], "dE": abs(r[0][0] - r[1][0]),
           "max_dF": float(np.abs(r[0][1] - r[1][1]).max()), "max_abs_F": float(np.abs(r[0][1]).max())}
    with open(os.path.join(out_dir, "convert_check.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="extract a MACE torch model for molink.jaxmlp.models.mace")
    ap.add_argument("model")
    ap.add_argument("out_dir")
    ap.add_argument("--cfg", default=None)
    ap.add_argument("--case", default="cubic")
    a = ap.parse_args(argv)
    src, cm = extract(a.model, a.out_dir)
    print(f"wrote polys.pkl, weights.npz, config.json to {a.out_dir}")
    if a.cfg:
        print(json.dumps(convert_check(src, cm, a.out_dir, a.cfg, a.case)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
