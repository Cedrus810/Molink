"""给 torch 臂做 FP32 模型文件(openmm_dev,只读使用;原模型不动)。
openmm-ml 1.6 的 precision='single' 对 MACE-OFF24_medium.model 报 "both inputs should have same dtype"
(模型文件里的 symmetric contraction 是固化为 FP64 的 fx GraphModule)。这里照 mace.cli.convert_e3nn_cueq 的做法:
用 extract_config_mace_model 的配置在 FP32 默认精度下重新构造模型,载入权重(转 FP32)。
  mace_off24m_f32.model        e3nn 版 FP32
  mace_off24m_f32_cueq.model   再经 mace 转换器得 cueq 版(layout ir_mul)FP32
核对:water306 cubic 上与原版 FP64 的能量、力差(CPU;cueq 版在 GPU 上核对,uniform_1d 只有 CUDA)。
用法:make_torch_f32.py <out_dir>
"""
import os
import sys

import numpy as np
import torch

OUT = sys.argv[1]
SRC = "/home/ruigengji/MLP/mace/MACE-OFF24_medium.model"
import ase  # noqa: E402
from mace.calculators import MACECalculator  # noqa: E402
from mace.cli.convert_e3nn_cueq import run as to_cueq  # noqa: E402
from mace.tools.scripts_utils import extract_config_mace_model  # noqa: E402

torch.set_default_dtype(torch.float64)
src = torch.load(SRC, map_location="cpu", weights_only=False).eval()
config = extract_config_mace_model(src)
config["use_reduced_cg"] = False  # 原版 MACE 的 CG 基(新版默认可能用约化基,权重形状不同)
print("config use_reduced_cg:", config.get("use_reduced_cg"), flush=True)
torch.set_default_dtype(torch.float32)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
m32 = src.__class__(**config)
sd = {k: (v.float().to(DEV) if v.is_floating_point() else v.to(DEV)) for k, v in src.state_dict().items()}
res = m32.load_state_dict(sd, strict=False)
bad_missing = [k for k in res.missing_keys if not k.endswith("_zeroed")]
if bad_missing or res.unexpected_keys:  # 只容许新版的 *_zeroed 标志缺失
    raise RuntimeError(f"state_dict mismatch: missing {bad_missing}, unexpected {res.unexpected_keys}")
print(f"loaded; missing only *_zeroed flags: {len(res.missing_keys)}", flush=True)
m32 = m32.float().to(DEV).eval()


def move_stray(model, dev):
    """fx 图模块里直接挂在属性上的常数张量(不是参数 / 缓冲区),.to() 与 map_location 都不搬;手动搬到 dev。"""
    n = 0
    for mod in model.modules():
        for k, v in list(vars(mod).items()):
            if isinstance(v, torch.Tensor) and v.device.type != torch.device(dev).type:
                setattr(mod, k, v.to(dev))
                n += 1
    return n


print(f"stray tensors moved to {DEV}: {move_stray(m32, DEV)}", flush=True)
assert all(p.dtype == torch.float32 for p in m32.parameters())
torch.save(m32, os.path.join(OUT, "mace_off24m_f32.model"))
try:
    import cuequivariance_torch  # noqa: F401  (180 副本环境里没有)
    cq = to_cueq(m32, return_model=True, layout="ir_mul", device=DEV).float().eval()
    torch.save(cq, os.path.join(OUT, "mace_off24m_f32_cueq.model"))
except ImportError:
    cq = None
    print("cuequivariance_torch not available: no cueq torch model", flush=True)

PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
c = np.load(os.path.join(PHASEA, "cfg.npz"))
atoms = ase.Atoms(symbols=[str(s) for s in c["cubic/sym"]], positions=c["cubic/pos"] * 10.0, cell=c["cubic/box"] * 10.0,
                  pbc=True)
torch.set_default_dtype(torch.float64)
atoms.calc = MACECalculator(models=src, device="cpu", default_dtype="float64")
e64, f64 = atoms.get_potential_energy(), atoms.get_forces()
torch.set_default_dtype(torch.float32)
atoms.calc = MACECalculator(models=m32, device=DEV, default_dtype="float32")
e32, f32 = atoms.get_potential_energy(), atoms.get_forces()
print(f"e3nn FP32 ({DEV}) vs FP64 (CPU): dE {abs(e32 - e64):.3e} eV, max dF {np.abs(f32 - f64).max():.3e} eV/A "
      f"(max |F| {np.abs(f64).max():.3f})", flush=True)
if cq is not None and torch.cuda.is_available():
    atoms.calc = MACECalculator(models=cq.cuda(), device="cuda", default_dtype="float32")
    ec, fc = atoms.get_potential_energy(), atoms.get_forces()
    print(f"cueq FP32 vs FP64 (GPU): dE {abs(ec - e64):.3e} eV, max dF {np.abs(fc - f64).max():.3e} eV/A", flush=True)
