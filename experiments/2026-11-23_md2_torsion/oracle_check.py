"""oracle(complex step)对 grad_check.py 里已对有限差分核对过的 Blondel–Karplus 解析式:300 个随机构型 × 3 种 func。
用法(181 系统 python,有 numpy):python3 oracle_check.py"""
import math
import sys

import numpy as np

sys.path.insert(0, "/home/ruigengji/molink/compiler")
from kernelcraft.operators.oracle.cv import cv_torsion_bias, torsion_angle  # noqa: E402

g = {}
exec(open(__file__.replace("oracle_check.py", "grad_check.py")).read().split("random.seed")[0], g)
rng = np.random.default_rng(3)
worst, worst_phi = 0.0, 0.0
for t in range(300):
    x = rng.uniform(-1, 1, (4, 3))
    ph = g["phi"](x.tolist())
    worst_phi = max(worst_phi, abs(torsion_angle(x, (0, 1, 2, 3)) - ph))
    for func, n, x0, c, k, at in (("none", 1, 0, 1, 10, 3.1), ("cos", 2, 0, 1, 50, 0.2), ("sin", 1, 0.3, 1.5, 50, -0.1)):
        e, f, s = cv_torsion_bias(x, (0, 1, 2, 3), func, n, x0, c, k, at)
        if func == "none":
            d = (ph - at) - 2 * math.pi * math.floor((ph - at + math.pi) / (2 * math.pi))
            dsd = 1.0
        else:
            arg = n * (ph - x0)
            d = c * (math.cos(arg) if func == "cos" else math.sin(arg)) - at
            dsd = -c * n * math.sin(arg) if func == "cos" else c * n * math.cos(arg)
        G = g["grad"](x.tolist())
        fa = np.array([[-k * d * dsd * G[a][q] for q in range(3)] for a in range(4)])
        worst = max(worst, float(np.abs(f - fa).max() / max(1.0, np.abs(fa).max())))
print("max |phi oracle - atan2|:", worst_phi, " max rel |F complex-step - analytic|:", worst)
