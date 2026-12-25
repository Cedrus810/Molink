"""两个有重叠的区域(水里的丙氨酸二肽,2269 原子):a = 二肽 + 最近的 10 个水,b = 第 6–20 近的水;重叠 5 个水。
写 pair_mlp 参数、容斥各项的区域文件(models/<项>.json)和 models/terms.json。"""
import json, os  # noqa: E401
import numpy as np, openmm as mm  # noqa: E401
from molink.jaxmlp import region
from molink.jaxmlp.models import pair_mlp
H = os.path.dirname(os.path.abspath(__file__)); M, O = f"{H}/models", f"{H}/../2026-12-22_region/models"
s, x, pep = mm.XmlSerializer.deserialize(open(f"{O}/system.xml").read()), np.load(f"{O}/pos.npy"), json.load(open(f"{O}/region.json"))
mass = np.array([s.getParticleMass(i)._value for i in range(len(x))]); inside = set(pep["atoms"])
oxygen = [i for i in range(len(x) - 2) if i not in inside and 15 < mass[i] < 17 and mass[i + 1] < 5 and mass[i + 2] < 5]
near = sorted(oxygen, key=lambda i: np.linalg.norm(x[i] - x[pep["atoms"]].mean(0)))
water = lambda a, b: [j for i in near[a:b] for j in (i, i + 1, i + 2)]  # noqa: E731
sym = dict(zip(pep["atoms"], pep["symbols"]))
symbols = [sym.get(i) or ("O" if mass[i] > 5 else "H") for i in range(len(x))]
terms = region.overlap_terms({"a": pep["atoms"] + water(0, 10), "b": water(5, 20)})
for t in terms:
    t["name"] = "_".join(t["regions"])
    json.dump(region.check({"n_system": len(x), "atoms": t["atoms"], "symbols": [symbols[i] for i in t["atoms"]]}), open(f"{M}/{t['name']}.json", "w"))
json.dump(terms, open(f"{M}/terms.json", "w")); json.dump(symbols, open(f"{M}/symbols.json", "w"))
if not os.path.isfile(f"{M}/pair.npz"):
    pair_mlp.make_params(f"{M}/pair.npz", ["H", "C", "N", "O"], 5)
json.dump({"params": f"{M}/pair.npz"}, open(f"{M}/pair.json", "w"))
print("\n".join(f"{t['name']} {len(t['atoms'])}" for t in terms))
