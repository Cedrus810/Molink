"""table_spline.coefficients 与 openmm-ES 的 ost_spline_host(OpenMM SplineFitter 本身:ost_spline1d、ost_spline2d)逐位比较。"""
import ctypes
import sys
import numpy as np
sys.path.insert(0, "/home/ruigengji/molink/compiler")
from kernelcraft.runtime import table_spline as ts

lib = ctypes.CDLL("/home/ruigengji/openmm-ES/build/molink/libost_spline_host.so")
D = ctypes.POINTER(ctypes.c_double)
lib.ost_spline1d.argtypes = [ctypes.c_int, D, D, ctypes.c_int, D]
lib.ost_spline2d.argtypes = [ctypes.c_int, ctypes.c_int, D, D, D, ctypes.c_int, D]
p = lambda a: a.ctypes.data_as(D)
rng = np.random.default_rng(5)
for periodic in (1, 0):
    for shape in ([24], [37, 37], [13, 9]):
        v = rng.normal(size=int(np.prod(shape))) * 3
        if periodic:
            if len(shape) == 1:
                v[-1] = v[0]
            else:
                V = v.reshape(shape[1], shape[0]); V[:, -1] = V[:, 0]; V[-1, :] = V[0, :]; v = V.ravel()
        lo, hi = (-np.pi, np.pi) if periodic else (-1.0, 2.0)
        axes = [np.linspace(lo, hi, n) for n in shape]
        mine = ts.coefficients(v, shape, [lo, hi] * len(shape), bool(periodic))
        if len(shape) == 1:
            d = np.zeros(shape[0]); lib.ost_spline1d(shape[0], p(axes[0]), p(v), periodic, p(d)); ref = np.concatenate([v, d])
        else:
            ref = np.zeros(16 * (shape[0] - 1) * (shape[1] - 1))
            lib.ost_spline2d(shape[0], shape[1], p(axes[0]), p(axes[1]), p(v), periodic, p(ref))
        print(f"periodic={periodic} shape={shape}: bitwise {np.array_equal(mine, ref)}  max|diff| {np.abs(mine - ref).max():.3g}"
              f"  (max|c| {np.abs(ref).max():.3g})")

# 3D(2026-12-15 晚):与 ost_spline3d(OpenMM create3DSpline)逐位比较
lib.ost_spline3d.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, D, D, D, D, ctypes.c_int, D]
for periodic in (1, 0):
    for shape in ([7, 6, 5], [12, 9, 10]):
        v = rng.normal(size=int(np.prod(shape))) * 3
        if periodic:
            V = v.reshape(shape[2], shape[1], shape[0])
            V[:, :, -1] = V[:, :, 0]; V[:, -1, :] = V[:, 0, :]; V[-1, :, :] = V[0, :, :]; v = V.ravel()
        lo, hi = (-np.pi, np.pi) if periodic else (-1.0, 2.0)
        axes = [np.linspace(lo, hi, n) for n in shape]
        mine = ts.coefficients(v, shape, [lo, hi] * 3, bool(periodic))
        ref = np.zeros(ts.n_coefficients(shape))
        rc = lib.ost_spline3d(shape[0], shape[1], shape[2], p(axes[0]), p(axes[1]), p(axes[2]), p(v), periodic, p(ref))
        print(f"periodic={periodic} shape={shape}: rc {rc} bitwise {np.array_equal(mine, ref)}  max|diff| {np.abs(mine - ref).max():.3g}"
              f"  (max|c| {np.abs(ref).max():.3g})")
