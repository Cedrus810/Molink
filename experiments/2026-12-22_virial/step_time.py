"""每步耗时:step_time.py <模型目录> <0|1 要不要维里与每原子能量> <每轮步数>。单模型、306 原子、Verlet 0.5 fs、mixed;预热 300 步,5 轮取中位数。"""
import sys, time
sys.path.insert(0, "<repo>/experiments/2026-12-22_compose/d5")
import numpy as np, openmm as mm  # noqa: E401,E402
from common import config, energy_forces, spec, system  # noqa: E402
from molink import compose  # noqa: E402
d, q, n = sys.argv[1], bool(int(sys.argv[2])), int(sys.argv[3])
s = system("cubic")
compose.attach(spec([d], n=1, edge_sharing="vectors", concurrency=False, **(dict(report_virial=True, report_atom_energies=True) if q else {})), s, log=lambda m: None)
it = mm.VerletIntegrator(5e-4)
c = mm.Context(s, it, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
c.setPositions(config("cubic")[2]); energy_forces(c); it.step(300); energy_forces(c)
r = []
for _ in range(5):
    t = time.perf_counter(); it.step(n); energy_forces(c); r.append((time.perf_counter() - t) / n * 1e3)
print(f"{np.median(r):.4f} ms/step  rounds {' '.join(f'{x:.4f}' for x in r)}", flush=True)
