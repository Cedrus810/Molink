"""任务 3 第 1 步:数 DPA4 截断(0.6 nm)以内的原子对,定压实容量 C2 = ceil(1.25 × 最大值)。
1.25 是 Claude 定的余量(没有依据):定小了第一次溢出就报错停下(用户 11-19 同意的检查),代价是重新导出再跑。"""
import math
import sys

import numpy as np

sys.path.insert(0, "/home/ruigengji/molink")
from molink.jaxmlp.export import brute_pairs  # noqa: E402

I = "/home/ruigengji/molink/experiments/2026-11-19_dpa4_openmm/inputs"
box = np.load(f"{I}/cubic_box.npy")
counts = {}
for tag in ("cubic", "md"):
    counts[tag] = len(brute_pairs(np.load(f"{I}/{tag}_pos.npy"), box, 0.6))
nve = np.load("/home/ruigengji/molink/experiments/2026-11-19_dpa4_openmm/nve_dt0.5_183.npz")
print("nve npz keys:", nve.files)
for k in nve.files:
    a = nve[k]
    if a.ndim >= 2 and a.shape[-1] == 3 and a.shape[-2] == 306:
        frames = a if a.ndim == 3 else a[None]
        counts["nve_last"] = len(brute_pairs(np.asarray(frames[-1], float), box, 0.6))
print("pairs within 0.6 nm:", counts)
mx = max(counts.values())
print("C2 =", math.ceil(1.25 * mx), "(1.25 x", mx, ")")
