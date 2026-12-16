"""P3.3 冒烟计时(2026-12-16):一个 MOLINKForce 挂 K 个互不依赖的 harm_direct 模块(N 原子),每步 ms,
setConcurrentModules false / true 交替 R 轮(同一进程、同一 GPU)。harm_direct 每次 enqueue = 一个逐原子 kernel +
一个单 block 的能量归约(N 大时归约只用 1 个 SM,串行时 K 个归约排队,并发时可以同时跑)。
只有这个力,Verlet。用法:bench.py <lib> <N> <K> <steps> <rounds> <out.json>"""
import json
import os
import sys
import time

import numpy as np
import openmm as mm

mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
import molinkforce  # noqa: E402

LIB, N, K, STEPS, ROUNDS, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
X = np.random.default_rng(5).uniform(-1.5, 1.5, (N, 3))


def context(conc):
    s = mm.System()
    for _ in range(N):
        s.addParticle(12.0)
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(LIB)
    f.setModuleConfig(json.dumps({"role": "harm_direct", "k": 10.0}))
    for k in range(1, K):
        f.addModule(LIB, json.dumps({"role": "harm_direct", "k": 10.0 + k}))
    f.setConcurrentModules(conc)
    s.addForce(f)
    c = mm.Context(s, mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    c.setPositions(X)
    c.getIntegrator().step(100)   # 预热
    c.getState(getEnergy=True)
    return c


ctx = {False: context(False), True: context(True)}
res = {"N": N, "K": K, "steps": STEPS, "ms_per_step": {"serial": [], "concurrent": []}}
for r in range(ROUNDS):
    for conc in (False, True):
        c = ctx[conc]
        t0 = time.perf_counter()
        c.getIntegrator().step(STEPS)
        c.getState(getEnergy=True)   # 等 GPU 做完
        res["ms_per_step"]["concurrent" if conc else "serial"].append(1e3 * (time.perf_counter() - t0) / STEPS)
for k, v in res["ms_per_step"].items():
    print(f"{k:10s} ms/step: " + " ".join(f"{x:.4f}" for x in v) + f"   median {np.median(v):.4f}")
json.dump(res, open(OUT, "w"), indent=1)
