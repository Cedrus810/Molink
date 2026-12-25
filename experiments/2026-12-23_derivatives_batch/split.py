"""二肽 ML/MM:按批算时每帧时间花在哪。MACE(22 原子)单独、只算 MM 部分(设坐标 + 一次评估)。"""
import json, sys, time  # noqa: E401
import numpy as np, openmm as mm  # noqa: E401
from molink.jaxmlp.batch import BatchModel
M = "<repo>/experiments/2026-12-22_region/models"
x, box, n = np.load(f"{M}/pos.npy"), np.load(f"{M}/box.npy"), 512
P, B = np.array([x + np.random.default_rng(k).normal(0, 0.002, x.shape) for k in range(n)]), np.broadcast_to(box, (n, 3, 3))
# energy+forces 批 256 在 11 GB 的 2080 Ti 上显存不够(要一次分配 4.9 GB)
for want, sizes in ((("energy",), (1, 16, 64, 256)), (("energy", "forces"), (1, 16, 64))) if len(sys.argv) < 2 else ():   # 带参数:只算 MM
    for size in sizes:
        b, k = BatchModel(f"{M}/mace_reg_sm_75", size), max(size, 64)
        b.evaluate(P[:size], B[:size], want=want); m = n if size > 1 else k
        t = []
        for _ in range(3):
            a = time.perf_counter(); b.evaluate(P[:m], B[:m], want=want); t.append((time.perf_counter() - a) / m * 1e3)
        print(f"MACE {'+'.join(want)}, batch {size}: {np.median(t):.3f} ms/frame", flush=True)
s = mm.XmlSerializer.deserialize(open(f"{M}/system.xml").read())
c = mm.Context(s, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"}); c.setPositions(P[0]); c.getState(getEnergy=True)
a = time.perf_counter()
for q, h in zip(P, B):
    c.setPeriodicBoxVectors(*[mm.Vec3(*map(float, v)) for v in h]); c.setPositions(q); c.getState(getEnergy=True)
print(f"MM part, {len(x)} atoms: {(time.perf_counter() - a) / n * 1e3:.3f} ms/frame")
