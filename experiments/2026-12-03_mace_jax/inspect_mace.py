"""读 MACE torch 模型的结构、超参数与权重形状(openmm_dev,CPU,只读)。用法:inspect_mace.py <model> <out.txt>"""
import sys
import torch
path, out = sys.argv[1], sys.argv[2]
m = torch.load(path, map_location="cpu", weights_only=False)
lines = [f"class {type(m).__module__}.{type(m).__name__}", f"dtype {next(m.parameters()).dtype}"]
for k in ("r_max", "num_interactions", "atomic_numbers", "avg_num_neighbors", "num_elements"):
    v = getattr(m, k, None)
    lines.append(f"{k} {v.tolist() if hasattr(v, 'tolist') else v}")
for name, mod in m.named_children():
    lines.append(f"child {name}: {type(mod).__name__}")
lines.append(repr(m))
lines.append("== state_dict")
for k, v in m.state_dict().items():
    lines.append(f"{k} {tuple(v.shape)} {v.dtype}")
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines[:12]))
