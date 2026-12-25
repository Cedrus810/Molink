"""穿插 States 后轨迹不逐位相同:是 States 改了动力学,还是模型的力本身不可重复?每种方式各跑两遍(同一进程、新 Context)。"""
import importlib.util, sys
R = "<repo>"; sys.path[:0] = [f"{R}/experiments/2026-12-22_reduction"]
import copy, numpy as np, openmm as mm  # noqa: E401,E402
from molink import compose  # noqa: E402
from molink.forces.states import States  # noqa: E402
from common import DIRS, config, water  # noqa: E402
sp = importlib.util.spec_from_file_location("region_check", f"{R}/experiments/2026-12-22_region/check.py"); region = importlib.util.module_from_spec(sp); sp.loader.exec_module(region)


def dipeptide():
    s = region.SYS(); k = region.SPEC(system_patches=copy.deepcopy(region.PATCH)); k["components"][0]["weight"] = {"parameter": "lam", "default": 1.0}
    compose.attach(k, s, log=lambda q: None); return s, region.X


def pair():   # 306 原子水,pair_mlp:之前验过 observe 穿插逐位相同
    s = water("cubic"); compose.attach({"molink_compose": 1, "execution": {"edge_sharing": "none", "concurrency": False}, "components": [
        {"id": "a", "manifest": "jax_mlp", "weight": {"parameter": "lam", "default": 1.0}, "instance": {"periodic": True, "model_dirs": list(DIRS["a"].values()), "force_group": 5}}]}, s, log=lambda q: None)
    f = mm.CustomExternalForce("lam*0.1*x"); f.addGlobalParameter("lam", 1.0); f.addParticle(0); f.setForceGroup(7); s.addForce(f)
    return s, config("cubic")[2]


for name, build in (("pair", pair), ("dipeptide MACE", dipeptide)):
    s, x = build(); out = {}
    for rep in range(2):
        for mode in ("plain", "getState", "states"):
            c = mm.Context(s, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed", "DeterministicForces": "true"})
            c.setPositions(x); h = States(c, [{"lam": v} for v in (0.0, 0.5, 1.0)], {"lam": 0.1}); tr = []
            for _ in range(10):
                c.getIntegrator().step(10); tr.append(c.getState(getPositions=True).getPositions(asNumpy=True)._value)
                h.evaluate() if mode == "states" else [c.getState(getEnergy=True, groups={5}) for _ in range(3)] if mode == "getState" else None
            out[mode, rep] = np.array(tr)
    ref = out["plain", 0]
    for k, v in out.items():
        print(f"{name:15s} {k[0]:9s} #{k[1]}: max |dx| vs plain #0 at step 10, 50, 100: " + ", ".join(f"{np.abs(v[i] - ref[i]).max():.1e}" for i in (0, 4, 9)), flush=True)
    c.setPositions(x); F = [np.asarray(c.getState(getForces=True).getForces(asNumpy=True)._value) for _ in range(3) if c.setPositions(x) is None]
    print(f"{name:15s} same coordinates evaluated again: force difference {max(np.abs(f - F[0]).max() for f in F):.1e} kJ/mol/nm (largest force {np.abs(F[0]).max():.0f})", flush=True)
