"""共享模板与 batch 的纯 KERNELCRAFT 计时(不经 OpenMM):tests/md/test_torsion.py 的 C2 形状用例(20 个成员、8 个唯一二面角),
force_region 计划各 launch() N 次后同步,交替 R 轮。用法:kernel_bench.py [N] [R] [M]:M > 0 时改用 M 个唯一二面角(随机 4 原子组,种子固定)× φ / cos / sin 三个偏置"""
import copy
import sys
import time

sys.path.insert(0, "/home/ruigengji/molink/compiler")
sys.path.insert(0, "/home/ruigengji/molink/compiler/kernelcraft/tests")
sys.path.insert(0, "/home/ruigengji/molink/compiler/kernelcraft/tests/md")
import numpy as np  # noqa: E402

from kernelcraft.backends.cuda import binding_table as bt  # noqa: E402
from kernelcraft.runtime import force_region  # noqa: E402
import test_torsion as T  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
R = int(sys.argv[2]) if len(sys.argv) > 2 else 6
lib = bt.load()
M = int(sys.argv[3]) if len(sys.argv) > 3 else 0
if M > 0:
    spec0, _ = T._spec([])
    na = spec0["system"]["n_particles"]
    rng = np.random.default_rng(20261208)
    quads, seen = [], set()
    while len(quads) < M:
        q = tuple(int(v) for v in rng.choice(na, 4, replace=False))
        if min(q, q[::-1]) not in seen:
            seen.add(min(q, q[::-1]))
            quads.append(q)
    ops = []
    for k, q in enumerate(quads):
        ops += [T._tors(f"t{k}", q, at=0.3), T._tors(f"c{k}", q, "cos", k=50.0, at=0.2),
                T._tors(f"s{k}", q, "sin", k=50.0, at=-0.1)]
    spec, x = T._spec(ops)
    print("atoms", na, "unique torsions", M, "members", len(ops), flush=True)
else:
    spec, x = T._spec(T._ops_c2_like())
box = np.asarray(spec["system"]["box"], dtype=np.float64)
runs = {}
for tag, cse in (("shared", True), ("batch", False)):
    r = force_region.export(copy.deepcopy(spec), torsion_cse=cse)
    pr = force_region.Prepared(lib, r)
    pr.set_inputs(x, box)
    runs[tag] = pr
print("ops:", {t: [d["op_name"] for d in pr.region["launches"]] for t, pr in runs.items()}, flush=True)
for pr in runs.values():  # 预热
    for _ in range(200):
        pr.launch()
lib.call("kc_sync")
res = {t: [] for t in runs}
for k in range(R):
    for t in (("shared", "batch") if k % 2 == 0 else ("batch", "shared")):
        pr = runs[t]
        lib.call("kc_sync")
        t0 = time.perf_counter()
        for _ in range(N):
            pr.launch()
        lib.call("kc_sync")
        res[t].append((time.perf_counter() - t0) / N * 1e6)
for t, v in res.items():
    print(t, "µs/launch:", " ".join(f"{u:.2f}" for u in v), "median", f"{np.median(v):.2f}", flush=True)
