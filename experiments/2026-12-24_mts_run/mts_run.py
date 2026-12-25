"""TYK2–ejm_31 结合态上的 `molink run` + mts(docs/DESIGN_2026-12-23_MTS.md)。
spec <文件> <every>   组合配置:NVE,内步 2 fs,every 个内步算一次慢力
script <every> <外步数>  同一配置不经 CLI:自己挂力、自己建积分器,打印总能量
count                 CUDA 上每个外步快、慢力各算几次(PythonForce 计数)"""
import json, os, sys  # noqa: E401
os.environ["LEG"] = "complex"; sys.path.insert(0, "<repo>/experiments/2026-12-23_tyk2_fe")
import numpy as np, openmm as mm  # noqa: E401,E402
import fe  # noqa: E402
from molink import compose, mts  # noqa: E402


def spec(every):
    s = fe.spec(); s["system_patches"] = [{"op": "subtract_region_mm", "atoms": s["system_patches"][0]["atoms"], "force_group": 5}]
    s["components"][0].pop("weight"); s["schedule"] = {"report": 50, "save": 200}; s["mts"] = {"slow": [5], "every": every, "step_ps": 0.002}
    return s


def driver(m, i):
    s = fe.SYS(); [s.removeForce(k) for k in reversed(range(s.getNumForces())) if isinstance(s.getForce(k), mm.CMMotionRemover)]
    x, box = fe.start()
    return {"system": s, "positions": x, "box": box, "platform": "CUDA", "properties": fe.PROP, "temperature": fe.T, "seed": 1}


def context(s, it, x, box):
    c = mm.Context(s, it, mm.Platform.getPlatformByName("CUDA"), fe.PROP); c.setPeriodicBoxVectors(*box); c.setPositions(x); c.setVelocitiesToTemperature(fe.T, 1)
    return c


mode = sys.argv[1] if __name__ == "__main__" else ""
if mode == "spec":
    json.dump(spec(int(sys.argv[3])), open(sys.argv[2], "w"), indent=1)
elif mode == "script":
    b = driver(None, None); s = b["system"]; plan = compose.attach(spec(int(sys.argv[2])), s, log=lambda m: None); c = context(s, mts.integrator(s, **plan["mts"]), b["positions"], b["box"])
    for k in range(int(sys.argv[3]) // 50):
        c.getIntegrator().step(50); st = c.getState(getEnergy=True); print(50 * (k + 1), repr(st.getPotentialEnergy()._value + st.getKineticEnergy()._value), flush=True)
elif mode == "count":
    b = driver(None, None); s, hits = b["system"], {0: 0, 5: 0}; n = s.getNumParticles()
    for g in hits:
        def zero(state, g=g):
            hits[g] += 1; return 0.0, np.zeros((n, 3))
        f = mm.PythonForce(zero); f.setForceGroup(g); s.addForce(f)
    c = context(s, mts.integrator(s, [5], 2, 0.002), b["positions"], b["box"]); c.getIntegrator().step(1); a = dict(hits); c.getIntegrator().step(20)
    print(f"20 outer steps, every 2: slow {hits[5] - a[5]}, fast {hits[0] - a[0]}")
