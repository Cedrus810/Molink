"""连续跑 vs 中途续跑(2026-12-16):两个 run 目录的 energies.csv、metad_fes.csv 逐字节相同,最后的 local_<step>.npz 里
V 与山丘数逐位相同。"""
import json
import os
import sys

import numpy as np

a, b = sys.argv[1], sys.argv[2]
ok = True
for f in ("energies.csv", "metad_fes.csv"):
    same = open(os.path.join(a, f), "rb").read() == open(os.path.join(b, f), "rb").read()
    n = len(open(os.path.join(a, f)).read().splitlines()) - 1
    print(f"{f}: {n} rows, identical {same}")
    ok &= same
la, lb = (json.load(open(os.path.join(d, "state.json")))["local"] for d in (a, b))
with np.load(os.path.join(a, la)) as za, np.load(os.path.join(b, lb)) as zb:
    for k in za.files:
        same = np.array_equal(za[k], zb[k])
        print(f"{la} {k}: identical {same}")
        ok &= same
print("compare_resume", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
