import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "<repo>/experiments/2026-12-22_compose/d5"]
import numpy as np, openmm as mm, yaml  # noqa: E401
from common_d5 import config, energy_forces, system as water  # noqa: E402,F401
from molink.doctor import device_arch  # noqa: E402
from molink.forces import attach  # noqa: E402
import molinkforce  # noqa: E402
R = "<repo>"
P = os.environ["PROBE_DIR"]
MF = yaml.safe_load(open(f"{R}/molink/forces/manifests/module_graph.yaml"))
ARCH = f"sm_{device_arch()}"
DIRS = {m: {k: f"{R}/experiments/{e}/models/pair_{k}_{ARCH}" for k in "xyv"} for m, e in (("a", "2026-12-22_virial"), ("b", "2026-12-22_reduction"))}
LIBS = {"jax": os.environ["MOLINK_JAX_MLP_LIB"], "pjrt": os.environ["MOLINK_PJRT_PLUGIN"], "edge_builder": os.environ["MOLINK_EDGE_BUILDER_LIB"]}
TRI = np.array([[3.0, 0, 0], [0.75, 2.75, 0], [-0.5, 0.5, 2.5]])
X = (np.random.default_rng(7).uniform(0.01, 0.99, (200, 3)) @ TRI).astype(np.float32).astype(float)


def probe(fmt, eps, **kw):
    return {"library": f"{P}/libmolink_abi_v1_probe_{fmt}.so", "config": {"eps": eps, "rc": 1.0}, **kw}


def box200():
    s = mm.System()
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in TRI])
    nb = mm.NonbondedForce(); nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic); nb.setCutoffDistance(1.0)
    for _ in range(200):
        s.addParticle(12.0); nb.addParticle(0.0, 0.1, 0.0)
    s.addForce(nb)
    return s


def models(system, weights=(None, None), observe=(False, False)):
    from molink.compose import graph
    return [{"id": m, "variants": graph.model_variants(m, {"model_dirs": list(DIRS[m].values()), "periodic": True}, system), "globals": None,
             "weight": w, "observe_only": o} for m, w, o in zip("ab", weights, observe)]


def make(inst, base, x, platform="CUDA", dt=5e-4, group=1):
    s = base()
    i = attach(s, MF, {"force_group": group, **inst})[0]
    c = mm.Context(s, mm.VerletIntegrator(dt), mm.Platform.getPlatformByName(platform), {"Precision": "mixed", "DeterministicForces": "true"} if platform == "CUDA" else {})
    c.setPositions(x)
    return c, molinkforce.MOLINKForce.cast(s.getForce(i))


def raw(f, c):
    """各模块力 K×N×3(没执行 / 不给力的为 None)"""
    out = []
    for m in range(f.getNumModules()):
        try:
            out.append(np.asarray(f.getModuleForces(c, m)).reshape(-1, 3))
        except Exception:  # noqa: BLE001
            out.append(None)
    return out
