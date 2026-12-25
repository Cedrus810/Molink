"""力场部分(水中二肽,PME,0.9 nm 截断)的 Hv 差分:步长、精度、截断处跳变的影响。只用 OpenMM,不碰 jax。"""
import importlib.util, json  # noqa: E401
import numpy as np, openmm as mm  # noqa: E401
M = "<repo>/experiments/2026-12-22_region/models"; X = np.load(f"{M}/pos.npy").astype(np.float32).astype(float); N = len(X); STEPS = (1e-6, 1e-5, 1e-4, 3e-4, 1e-3)
rng = np.random.default_rng(0); v = rng.normal(size=(N, 3)); v /= np.sqrt((v ** 2).sum(1)).max()


def hv(precision, kind):
    s = mm.XmlSerializer.deserialize(open(f"{M}/system.xml").read())
    for i in reversed(range(s.getNumForces())):
        f = s.getForce(i)
        if isinstance(f, mm.NonbondedForce):
            if kind == "bonded only":
                s.removeForce(i)
            elif kind == "no jump":   # 实空间静电与 LJ 在截断处都降到 0:LJ 用开关函数,Ewald 误差容限 1e-6
                f.setUseSwitchingFunction(True); f.setSwitchingDistance(0.75); f.setEwaldErrorTolerance(1e-6); f.setUseDispersionCorrection(False)
    c = mm.Context(s, mm.VerletIntegrator(1e-3), mm.Platform.getPlatformByName("CUDA"), {"Precision": precision})
    F = lambda x: (c.setPositions(x), np.asarray(c.getState(getForces=True).getForces(asNumpy=True)._value))[1]  # noqa: E731
    return {h: -(F(X + h * v) - F(X - h * v)) / (2 * h) for h in STEPS}


for kind in ("as built", "no jump", "bonded only"):
    r = {p: hv(p, kind) for p in ("double", "mixed")}; ref = r["double"][1e-4]; top = np.abs(ref).max()
    print(f"{kind}: largest element {top:.0f}; off the double-precision value at 1e-4 nm (largest / 99% / median over atoms)")
    for p in r:
        print(f"   {p:6s} " + "; ".join(f"{h:g}: {np.abs(q - ref).max():.2g} / {np.percentile(np.abs(q - ref).max(1), 99):.2g} / {np.median(np.abs(q - ref).max(1)):.2g}" for h, q in r[p].items()), flush=True)
