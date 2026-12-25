"""纯 OpenMM(不载入 MOLINK):checkpoint 续跑在 Langevin 下是否逐位。同一水盒,NonbondedForce 参数全 0(自由粒子,tile 数随扩散增加)。"""
import sys
sys.path[:0] = ["<repo>/experiments/2026-12-22_compose/d5"]
import numpy as np, openmm as mm  # noqa: E401,E402
from common import config, system  # noqa: E402
pos = config("cubic")[2]
print("openmm", mm.version.version, "MOLINK loaded:", "molinkforce" in sys.modules)


def ctx(dt):
    g = mm.LangevinMiddleIntegrator(300, 1.0, dt)
    g.setRandomNumberSeed(7)
    return mm.Context(system("cubic"), g, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed", "DeterministicForces": "true"})


V = lambda c: np.asarray(c.getState(getVelocities=True).getVelocities(asNumpy=True)._value)  # noqa: E731
for dt in (0.0005, 0.002, 0.004):
    for at in (30, 60, 100):
        a = ctx(dt)
        a.setPositions(pos)
        a.setVelocitiesToTemperature(300, 5)
        a.getIntegrator().step(at)
        b = ctx(dt)
        b.loadCheckpoint(a.createCheckpoint())
        first = None
        for k in range(1, 201):
            a.getIntegrator().step(1), b.getIntegrator().step(1)
            if (V(a) != V(b)).any():
                first = k
                break
        print(f"dt {dt} ps, checkpoint at {at}: " + (f"first difference at step +{first}" if first else "identical for 200 steps"), flush=True)
