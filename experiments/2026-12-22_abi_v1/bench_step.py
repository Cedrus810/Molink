"""每步耗时:edge_builder + 两个 shared_vec pair_mlp + 反向(306 原子,CUDA mixed)。一个进程测一种构建;打印 5 段各 1500 步的 ms/步。"""
import os
import sys
import time

import numpy as np

sys.argv = ["vcheck", "cubic", "", "<repo>/experiments/2026-12-16_shared_edges/v_shared", "-", "9000", "0.5", "/dev/null"]
src = open("<repo>/experiments/2026-12-16_shared_edges/vcheck.py").read().split("\ns = system()\n")[0]
exec(compile(src.replace("os.path.abspath(__file__)", "'<repo>/experiments/2026-12-16_shared_edges/x'"), "vcheck", "exec"))
s = system()  # noqa: F821
attach(s, MANIFEST, v_inst(1, 2))  # noqa: F821
ctx = mm.Context(s, mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})  # noqa: F821
ctx.setPositions(POS)  # noqa: F821
it, t = ctx.getIntegrator(), []
it.step(500)
for _ in range(5):
    ctx.getState(getEnergy=True)
    t0 = time.perf_counter()
    it.step(1500)
    ctx.getState(getEnergy=True)
    t.append((time.perf_counter() - t0) / 1.5)
print(os.environ["BENCH"], " ".join(f"{x:.4f}" for x in t), f"median {np.median(t):.4f} ms/step", flush=True)
