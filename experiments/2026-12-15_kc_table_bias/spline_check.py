"""table_spline.coefficients / evaluate 对 OpenMM Continuous{1,2}DFunction(周期与非周期)在 Reference 平台 double 下核对:
随机节点值、随机点(周期轴含网格外,检查折回)的值与导数。导数:本实现用复数步长,OpenMM 取力。"""
import sys

import numpy as np
import openmm as mm

sys.path.insert(0, "/home/ruigengji/molink/compiler")
from kernelcraft.runtime import table_spline as ts  # noqa: E402

rng = np.random.default_rng(1)
plat = mm.Platform.getPlatformByName("Reference")


def omm_values(fn, dim, pts):
    f = mm.CustomCompoundBondForce(1, "tab(x1)" if dim == 1 else "tab(x1, y1)")
    f.addTabulatedFunction("tab", fn)
    f.addBond([0], [])
    s = mm.System()
    s.addParticle(1.0)
    s.addForce(f)
    c = mm.Context(s, mm.VerletIntegrator(1e-3), plat)
    out = []
    for p in pts:
        c.setPositions([[p[0], p[1] if dim == 2 else 0.0, 0.0]])
        st = c.getState(getEnergy=True, getForces=True)
        out.append((st.getPotentialEnergy()._value, -np.array(st.getForces(asNumpy=True)._value[0][:dim])))
    return out


for periodic in (True, False):
    lo, hi = (-np.pi, np.pi) if periodic else (-1.0, 2.0)
    for dim, shape in ((1, [24]), (2, [13, 9])):
        v = rng.normal(size=int(np.prod(shape))) * 3
        if periodic:
            if dim == 1:
                v[-1] = v[0]
            else:
                V = v.reshape(shape[1], shape[0])
                V[:, -1] = V[:, 0]
                V[-1, :] = V[0, :]
                v = V.ravel()
        lim = [lo, hi] * dim
        co = ts.coefficients(v, shape, lim, periodic)
        if dim == 1:
            fn = mm.Continuous1DFunction(list(v), lo, hi, periodic)
        else:
            fn = mm.Continuous2DFunction(shape[0], shape[1], list(v), lo, hi, lo, hi, periodic)
        span = hi - lo
        pad = 0.6 * span if periodic else 0.0
        pts = rng.uniform(lo - pad, hi + pad, size=(200, 2))
        ref = omm_values(fn, dim, pts)
        de = dg = 0.0
        for p, (e, g) in zip(pts, ref):
            mine = ts.evaluate(co, shape, p[:dim], lim, periodic)
            h = 1e-30
            gm = [np.imag(ts.evaluate(co, shape, [p[a] + (1j * h if a == b else 0) for a in range(dim)], lim,
                                      periodic)) / h for b in range(dim)]
            de = max(de, abs(mine - e))
            dg = max(dg, float(np.abs(np.array(gm) - g).max()))
        print(f"periodic={periodic} dim={dim} shape={shape}: max|dE| {de:.3g}  max|dgrad| {dg:.3g}  "
              f"(max|v| {np.abs(v).max():.3g})", flush=True)
