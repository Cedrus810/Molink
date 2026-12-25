"""逐步找续跑的第一处分叉:坐标、速度各有多少原子不同;b 是装载 checkpoint 的 Context。"""
import sys
sys.path[:0] = ["<repo>/experiments/2026-12-22_substrate", "<repo>/experiments/2026-12-22_compose/d5"]
import numpy as np, openmm as mm  # noqa: E401,E402
from common import config, spec, system  # noqa: E402
from e2e import DIRS  # noqa: E402
from molink import compose  # noqa: E402
_s, box, pos, _r = config("cubic")


def ctx(kind, order="candidate"):
    s = system("cubic")
    nb = next(f for f in s.getForces() if isinstance(f, mm.NonbondedForce))
    if kind in ("lj", "lj+model"):
        for i in range(s.getNumParticles()):
            nb.setParticleParameters(i, 0.0, 0.25, 0.3)
    if "model" in kind:
        compose.attach(spec(DIRS, n=1, edge_sharing="vectors", edge_order=order), s, log=lambda m: None)
    g = mm.LangevinMiddleIntegrator(300, 1.0, 0.0005)
    g.setRandomNumberSeed(7)
    return mm.Context(s, g, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed", "DeterministicForces": "true"})


def xv(c):
    st = c.getState(getPositions=True, getVelocities=True)
    return np.asarray(st.getPositions(asNumpy=True)._value), np.asarray(st.getVelocities(asNumpy=True)._value)


for kind, order in (("zero", ""), ("lj", ""), ("model", "candidate"), ("model", "sorted"), ("lj+model", "sorted")):
    a = ctx(kind, order or "candidate")
    a.setPositions(pos)
    a.setVelocitiesToTemperature(300, 5)
    a.getIntegrator().step(100)
    b = ctx(kind, order or "candidate")
    b.loadCheckpoint(a.createCheckpoint())
    out = []
    for k in range(1, 61):
        a.getIntegrator().step(1), b.getIntegrator().step(1)
        (xa, va), (xb, vb) = xv(a), xv(b)
        n = int((va != vb).any(1).sum())
        if n:
            out.append(f"step +{k}: {n}/306 atoms, max dv {np.abs(va - vb).max():.1e} dx {np.abs(xa - xb).max():.1e}")
        if len(out) == 3:
            break
    print(f"{kind} {order}: " + ("; ".join(out) or "identical for 60 steps"), flush=True)
