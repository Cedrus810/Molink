"""恢复点续跑为什么不逐位:连续 200 步 vs 100 步存 checkpoint → 新 Context 装载 → 再 100 步。变体:力(模型 / 普通 LJ)、键、补丁、积分器。
每 10 步打印最大坐标差(nm)。"""
import sys
sys.path[:0] = ["<repo>/experiments/2026-12-22_substrate", "<repo>/experiments/2026-12-22_compose/d5"]
import numpy as np, openmm as mm  # noqa: E401,E402
from common import config, spec, system  # noqa: E402
from e2e import DIRS, add_bonds, make_spec  # noqa: E402
from molink import compose  # noqa: E402
from molink.system_patch import apply_patches  # noqa: E402

_s, box, pos, _r = config("cubic")


def ctx(model, bonds, patch, lang):
    s = system("cubic")
    if bonds:
        add_bonds(s)
    if patch:
        apply_patches(s, make_spec()["system_patches"])
    if model:
        compose.attach(spec(DIRS, edge_sharing="vectors", concurrency=True), s)
    else:   # 普通非键:给 NonbondedForce 真参数
        nb = next(f for f in s.getForces() if isinstance(f, mm.NonbondedForce))
        for i in range(s.getNumParticles()):
            nb.setParticleParameters(i, 0.0, 0.25, 0.3)
    g = mm.LangevinMiddleIntegrator(300, 1.0, 0.0005) if lang else mm.VerletIntegrator(0.0005)
    if lang:
        g.setRandomNumberSeed(7)
    c = mm.Context(s, g, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed", "DeterministicForces": "true"})
    return c


X = lambda c: np.asarray(c.getState(getPositions=True).getPositions(asNumpy=True)._value)  # noqa: E731
CASES = {"model+bonds+patch, Langevin": (1, 1, 1, 1), "model, Langevin": (1, 0, 0, 1), "model+bonds, Langevin": (1, 1, 0, 1), "model+bonds, Verlet": (1, 1, 0, 0),
                "plain LJ+bonds, Langevin (no MOLINK)": (0, 1, 0, 1)}
if len(sys.argv) > 1 and sys.argv[1]:
    CASES = {k: v for k, v in CASES.items() if k.startswith(sys.argv[1])}
for name, v in CASES.items():
    a = ctx(*v)
    a.setPositions(pos)
    a.setVelocitiesToTemperature(300, 5)
    a.getIntegrator().step(100)
    chk = a.createCheckpoint()
    b = ctx(*v)
    b.loadCheckpoint(chk)
    d = [float(np.abs(X(a) - X(b)).max())]
    for _ in range(10):
        a.getIntegrator().step(10), b.getIntegrator().step(10)
        d.append(float(np.abs(X(a) - X(b)).max()))
    print(f"{name:40s}", " ".join(f"{x:.0e}" for x in d), flush=True)
