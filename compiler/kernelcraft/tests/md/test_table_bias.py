"""cv_table_bias(ABI 15,2026-12-15):通用表偏置,轴 = 二面角或距离,周期或截断。

语义:openmm-ES physics_contract §5(OpenMM Continuous{1,2}DFunction 的样条;非周期 = 自然样条,自变量截断到
[clamp_lo, clamp_hi],缺省为网格往里收 8 ulp,超出时偏置取边界值、力为 0,用户决定 N1)。
判据同 test_torsion / test_torsion_table:kernel vs oracle(同一样条公式;力用复数步长),能量相对 1e-12,
力 max|ΔF| ≤ 1e-10·max(max|F|, 1)。样条系数与 OpenMM SplineFitter 的逐位一致性见
experiments/2026-12-15_kc_table_bias/ost_compare.py(非周期也比过)。
"""
import copy
import math

import numpy as np
import pytest

from kernelcraft.frontends import validate as fv
from kernelcraft.lowering import templates as tpl
from kernelcraft.operators.oracle.cv import cv_table_bias, torsion_angle
from kernelcraft.operators.oracle.geometry import displacement, norm
from kernelcraft.runtime import table_spline as ts
from kernelcraft.verification import systems


def _op(name, axes, periodic, n, table="t", **extra):
    """axes = [(kind, atoms, lo, hi), ...];n = [nx(, ny)]。"""
    p = {"periodic": periodic, "table": table, "nx": n[0]}
    for k, (kind, atoms, lo, hi) in enumerate(axes):
        sfx = "" if k == 0 else "2"
        p.update({"kind" + sfx: kind, "atoms" + sfx: {"indices": list(atoms)}, "lo" + sfx: lo, "hi" + sfx: hi})
    if len(axes) == 2:
        p["ny"] = n[1]
    p.update(extra)
    return {"name": name, "type": "cv_table_bias", "kind": "force_provider", "params": p,
            "inputs": [{"buffer": "positions", "epoch": "t"}],
            "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}


def _spec(ops):
    spec, m, x, v, refs = systems.cv_md_system(0, 0)
    spec["operators"] = list(ops)
    spec["contract"]["operators_declared"] = [o["name"] for o in ops]
    return spec, x


def _dist(x, box, i, j):
    return float(norm(displacement(x[j], x[i], box)))


def _values(shape, seed, periodic):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=int(np.prod(shape))) * 5
    if periodic:
        if len(shape) == 1:
            v[-1] = v[0]
        else:
            V = v.reshape(shape[1], shape[0])
            V[:, -1] = V[:, 0]
            V[-1, :] = V[0, :]
            v = V.ravel()
    return v


# ---------------------------------------------------------------- 无 GPU


def test_frontend():
    codes = lambda ops: {dd.code for dd in fv.validate_spec(_spec(ops)[0], check_files=False)}
    assert not codes([_op("a", [("distance", (0, 1), 0.05, 0.6)], 0, [30])])
    assert not codes([_op("a", [("distance", (0, 1), 0.05, 0.6), ("torsion", (1, 2, 3, 4), -math.pi, math.pi)], 0,
                          [20, 15])])
    assert "KC-P106" in codes([_op("a", [("distance", (0, 1), 0.05, 0.6)], 1, [30])])        # 距离不能周期
    assert "KC-P108" in codes([_op("a", [("distance", (0, 1, 2), 0.05, 0.6)], 0, [30])])     # 距离要 2 个原子
    assert "KC-P108" in codes([_op("a", [("torsion", (0, 1), -3.0, 3.0)], 0, [30])])
    assert "KC-P106" in codes([_op("a", [("distance", (0, 1), 0.6, 0.05)], 0, [30])])        # lo < hi
    bad = _op("a", [("distance", (0, 1), 0.05, 0.6)], 0, [30])
    bad["params"]["kind2"] = "distance"                                                       # 2D 参数不全
    assert "KC-P106" in codes([bad])


def test_default_clamp_is_openmm_es_8ulp():
    (ax,) = tpl.table_axes(_op("a", [("distance", (0, 1), 0.05, 0.6)], 0, [30])["params"])
    m = 8 * math.ulp(0.6)
    assert ax[4] == 0.05 + m and ax[5] == 0.6 - m
    (ax,) = tpl.table_axes(_op("a", [("distance", (0, 1), 0.05, 0.6)], 0, [30], clamp_lo=0.1, clamp_hi=0.5)["params"])
    assert ax[4:6] == (0.1, 0.5)


# ---------------------------------------------------------------- GPU


@pytest.fixture(scope="module")
def lib():
    from kernelcraft.backends.cuda import binding_table as bt
    try:
        return bt.load()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"GPU kernel 不可用:{e}")


def _run(lib, spec, x, coeffs, fuse=False, refs=None, base_dir=None):
    from kernelcraft.runtime import force_region
    r = force_region.export(copy.deepcopy(spec), fuse=fuse, refs=refs, base_dir=base_dir)
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    return force_region.run(lib, r, x, box, tables={"t": coeffs})


def _oracle(spec, x, coeffs, refs=None, base_dir=None):
    (o,) = [o for o in spec["operators"] if o["type"] == "cv_table_bias"]
    p = o["params"]
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    return cv_table_bias(x, tpl.table_axes(p, base_dir, refs=(refs or {}).get(o["name"])), p["periodic"], tpl.table_shape(p),
                         coeffs, box)


def _close(f, e, eo, fo, need_force=True):
    assert abs(e - eo) <= 1e-12 * max(abs(eo), 1.0), (e, eo)
    assert float(np.abs(f - fo).max()) <= 1e-10 * max(float(np.abs(fo).max()), 1.0), float(np.abs(f - fo).max())
    if need_force:
        assert float(np.abs(fo).max()) > 1e-3


def test_distance_1d_inside(lib):
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    d = _dist(x, box, 0, 5)
    lo, hi = d - 0.3, d + 0.4
    spec, x = _spec([_op("a", [("distance", (0, 5), lo, hi)], 0, [30])])
    co = ts.coefficients(_values([30], 1, False), [30], [lo, hi], periodic=False)
    f, e = _run(lib, spec, x, co)
    eo, fo, s1 = _oracle(spec, x, co)
    assert abs(s1 - d) < 1e-12
    _close(f, e, eo, fo)


def test_distance_clamped_outside(lib):
    """距离超出网格上沿:能量 = 上沿截断点的值,表的力为 0(physics_contract §5 N1)。"""
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    d = _dist(x, box, 0, 5)
    lo, hi = d - 0.5, d - 0.1
    spec, x = _spec([_op("a", [("distance", (0, 5), lo, hi)], 0, [25])])
    co = ts.coefficients(_values([25], 2, False), [25], [lo, hi], periodic=False)
    f, e = _run(lib, spec, x, co)
    eo, fo, _ = _oracle(spec, x, co)
    _close(f, e, eo, fo, need_force=False)
    assert not np.any(f) and not np.any(fo)
    chi = hi - 8 * math.ulp(max(abs(lo), abs(hi)))
    assert e == pytest.approx(ts.evaluate(co, [25], [chi], [lo, hi], False), rel=1e-12)


@pytest.mark.parametrize("periodic", [0, 1])
def test_2d(lib, periodic):
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    if periodic:
        axes = [("torsion", (0, 1, 2, 3), -math.pi, math.pi), ("torsion", (1, 2, 3, 4), -math.pi, math.pi)]
        shape = [13, 9]
    else:
        d = _dist(x, box, 2, 7)
        axes = [("distance", (2, 7), d - 0.2, d + 0.3), ("torsion", (1, 2, 3, 4), -math.pi, math.pi)]
        shape = [17, 11]
    spec, x = _spec([_op("a", axes, periodic, shape)])
    lim = [v for a in axes for v in a[2:]]
    co = ts.coefficients(_values(shape, 3, periodic), shape, lim, periodic=bool(periodic))
    f, e = _run(lib, spec, x, co)
    eo, fo, _ = _oracle(spec, x, co)
    _close(f, e, eo, fo)


def test_periodic_matches_torsion_table_op(lib):
    """周期二面角表:cv_table_bias 与 cv_torsion_table_bias 用同一张系数表,结果在判据内一致。"""
    shape = [13, 9]
    co = ts.coefficients(_values(shape, 4, True), shape)
    spec, x = _spec([_op("a", [("torsion", (0, 1, 2, 3), -math.pi, math.pi),
                               ("torsion", (1, 2, 3, 4), -math.pi, math.pi)], 1, shape)])
    f1, e1 = _run(lib, spec, x, co)
    op2 = {"name": "b", "type": "cv_torsion_table_bias", "kind": "force_provider",
           "params": {"atoms": {"indices": [0, 1, 2, 3]}, "atoms2": {"indices": [1, 2, 3, 4]}, "nx": 13, "ny": 9,
                      "table": "t"},
           "inputs": [{"buffer": "positions", "epoch": "t"}],
           "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}
    spec2, _ = _spec([op2])
    f2, e2 = _run(lib, spec2, x, co)
    _close(f1, e1, e2, f2)


# ---------------------------------------------------------------- 角度轴与 3D 表(2026-12-15 晚)


def _op3(name, axes, periodic, n, table="t"):
    op = _op(name, axes[:2], periodic, n[:2], table)
    kind, atoms, lo, hi = axes[2]
    op["params"].update(kind3=kind, atoms3={"indices": list(atoms)}, lo3=lo, hi3=hi, nz=n[2])
    return op


def _angle(x, box, a):
    u, v = displacement(x[a[0]], x[a[1]], box), displacement(x[a[2]], x[a[1]], box)
    return math.atan2(float(np.linalg.norm(np.cross(u, v))), float(np.dot(u, v)))


def test_frontend_3d_and_angle():
    codes = lambda ops: {dd.code for dd in fv.validate_spec(_spec(ops)[0], check_files=False)}
    ok3 = _op3("a", [("distance", (0, 1), 0.05, 0.6), ("angle", (1, 2, 3), 0.0, math.pi),
                     ("torsion", (2, 3, 4, 5), -math.pi, math.pi)], 0, [8, 7, 6])
    assert not codes([ok3])
    assert "KC-P108" in codes([_op("a", [("angle", (1, 2), 0.0, math.pi)], 0, [20])])        # 角度要 3 个原子
    assert "KC-P106" in codes([_op("a", [("angle", (1, 2, 3), 0.0, math.pi)], 1, [20])])     # 角度不能周期
    bad = copy.deepcopy(ok3)
    del bad["params"]["nz"]
    assert "KC-P106" in codes([bad])


def test_spline_3d_vs_openmm():
    mm = pytest.importorskip("openmm")
    rng = np.random.default_rng(9)
    for periodic in (True, False):
        shape = [7, 6, 5]
        lo, hi = (-math.pi, math.pi) if periodic else (-1.0, 2.0)
        v = rng.normal(size=int(np.prod(shape))) * 3
        if periodic:
            V = v.reshape(shape[2], shape[1], shape[0])
            V[:, :, -1] = V[:, :, 0]
            V[:, -1, :] = V[:, 0, :]
            V[-1, :, :] = V[0, :, :]
            v = V.ravel()
        co = ts.coefficients(v, shape, [lo, hi] * 3, periodic)
        fn = mm.Continuous3DFunction(*shape, list(v), lo, hi, lo, hi, lo, hi, periodic)
        f = mm.CustomCompoundBondForce(1, "tab(x1, y1, z1)")
        f.addTabulatedFunction("tab", fn)
        f.addBond([0], [])
        s = mm.System()
        s.addParticle(1.0)
        s.addForce(f)
        c = mm.Context(s, mm.VerletIntegrator(1e-3), mm.Platform.getPlatformByName("Reference"))
        for p in rng.uniform(lo, hi, size=(20, 3)) if not periodic else rng.uniform(-5, 5, size=(20, 3)):
            c.setPositions([list(p)])
            e = c.getState(getEnergy=True).getPotentialEnergy()._value
            assert abs(ts.evaluate(co, shape, list(p), [lo, hi] * 3, periodic) - e) <= 1e-12 * max(1.0, np.abs(v).max())


def test_angle_1d(lib):
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    th = _angle(x, box, (3, 4, 5))
    lo, hi = max(th - 0.6, 0.0), min(th + 0.5, math.pi)
    spec, x = _spec([_op("a", [("angle", (3, 4, 5), lo, hi)], 0, [25])])
    co = ts.coefficients(_values([25], 6, False), [25], [lo, hi], periodic=False)
    f, e = _run(lib, spec, x, co)
    eo, fo, s1 = _oracle(spec, x, co)
    assert abs(s1 - th) < 1e-12
    _close(f, e, eo, fo)


@pytest.mark.parametrize("periodic", [0, 1])
def test_3d(lib, periodic):
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    if periodic:
        axes = [("torsion", (0, 1, 2, 3), -math.pi, math.pi), ("torsion", (1, 2, 3, 4), -math.pi, math.pi),
                ("torsion", (2, 3, 4, 5), -math.pi, math.pi)]
        shape = [9, 8, 7]
    else:
        d = _dist(x, box, 2, 7)
        th = _angle(x, box, (3, 4, 5))
        axes = [("distance", (2, 7), d - 0.2, d + 0.3), ("angle", (3, 4, 5), max(th - 0.6, 0.0), min(th + 0.5, math.pi)),
                ("torsion", (1, 2, 3, 4), -math.pi, math.pi)]
        shape = [10, 8, 9]
    spec, x = _spec([_op3("a", axes, periodic, shape)])
    lim = [v for a in axes for v in a[2:]]
    vals = _values([int(np.prod(shape))], 7, False)
    if periodic:
        V = vals.reshape(shape[2], shape[1], shape[0])
        V[:, :, -1] = V[:, :, 0]
        V[:, -1, :] = V[:, 0, :]
        V[-1, :, :] = V[0, :, :]
        vals = V.ravel()
    co = ts.coefficients(vals, shape, lim, periodic=bool(periodic))
    f, e = _run(lib, spec, x, co)
    eo, fo, _ = _oracle(spec, x, co)
    _close(f, e, eo, fo)



# ---------------------------------------------------------------- RMSD 与配位数轴(2026-12-16)

GRP = list(range(0, 16))


def _ref(x, seed=0):
    rng = np.random.default_rng(seed)
    y = x[GRP] + rng.normal(scale=0.06, size=(len(GRP), 3))
    a = rng.normal(size=3)
    a /= np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + np.sin(0.6) * K + (1 - np.cos(0.6)) * K @ K
    return y @ R.T + np.array([0.2, -0.4, 0.9])


def _rmsd_axis(op, sfx, squared=None):
    op["params"]["kind" + sfx] = "rmsd"
    op["params"]["atoms" + sfx] = {"indices": GRP}
    op["params"]["ref_file" + sfx] = "unused.npy"  # 测试经 refs 传参考坐标
    if squared is not None:
        op["params"]["squared" + sfx] = squared
    return op


def _coord_axis(op, sfx, r0=0.35, p=6):
    op["params"].update({"kind" + sfx: "coordination", "atoms" + sfx: {"indices": list(range(0, 8))},
                         "atoms_b" + sfx: {"indices": list(range(5, 20))}, "r0" + sfx: r0, "p" + sfx: p})
    return op


def test_frontend_group_axes():
    codes = lambda ops: {dd.code for dd in fv.validate_spec(_spec(ops)[0], check_files=False)}
    op = _rmsd_axis(_op("a", [("distance", (0, 1), 0.0, 0.5)], 0, [20]), "")
    assert not codes([op])
    del op["params"]["ref_file"]
    assert "KC-P106" in codes([op])
    op = _coord_axis(_op("a", [("distance", (0, 1), 0.0, 9.0)], 0, [20]), "")
    assert not codes([op])
    del op["params"]["r0"]
    assert "KC-P106" in codes([op])
    op = _rmsd_axis(_op("a", [("torsion", (0, 1, 2, 3), -math.pi, math.pi)], 1, [20]), "")
    assert "KC-P106" in codes([op])                                                          # rmsd 不能周期


def _rmsd_val(x, box, ref, squared=0):
    from kernelcraft.operators.oracle.cv import cv_rmsd_value
    return cv_rmsd_value(x, GRP, ref, squared, box)[0]


def _coord_val(x, box, r0=0.35, p=6):
    from kernelcraft.operators.oracle.cv import _axis_value
    return float(_axis_value(x, "coordination", list(range(0, 8)), box, {"group_b": list(range(5, 20)), "r0": r0, "p": p}))


@pytest.mark.parametrize("squared", [0, 1])
def test_rmsd_axis_1d(lib, squared):
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    ref = _ref(x)
    s0 = _rmsd_val(x, box, ref, squared)
    lo, hi = s0 * 0.5, s0 * 1.6
    op = _rmsd_axis(_op("a", [("distance", (0, 1), lo, hi)], 0, [30]), "", squared)
    op["params"].update(lo=lo, hi=hi)
    spec, x = _spec([op])
    refs = {"a": {"": ref}}
    co = ts.coefficients(_values([30], 11, False), [30], [lo, hi], periodic=False)
    f, e = _run(lib, spec, x, co, refs=refs)
    eo, fo, s1 = _oracle(spec, x, co, refs)
    assert abs(s1 - s0) < 1e-12
    _close(f, e, eo, fo)


def test_coordination_axis_1d(lib):
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    c0 = _coord_val(x, box)
    lo, hi = c0 - 2.0, c0 + 3.0
    spec, x = _spec([_coord_axis(_op("a", [("distance", (0, 1), lo, hi)], 0, [25]), "")])
    co = ts.coefficients(_values([25], 12, False), [25], [lo, hi], periodic=False)
    f, e = _run(lib, spec, x, co)
    eo, fo, s1 = _oracle(spec, x, co)
    assert abs(s1 - c0) < 1e-12
    _close(f, e, eo, fo)


def test_rmsd_torsion_coordination_3d_and_pbc(lib):
    """3 轴(RMSD × 二面角 × 配位数,非周期);再把部分组原子平移整数个盒长,结果不变。"""
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    ref = _ref(x, 1)
    s0, c0 = _rmsd_val(x, box, ref), _coord_val(x, box)
    op = _op3("a", [("distance", (0, 1), s0 * 0.5, s0 * 1.6), ("torsion", (2, 3, 4, 5), -math.pi, math.pi),
                    ("distance", (0, 1), c0 - 2.0, c0 + 3.0)], 0, [9, 8, 10])
    _rmsd_axis(op, "")
    _coord_axis(op, "3")
    spec, x = _spec([op])
    refs = {"a": {"": ref}}
    shape = [9, 8, 10]
    lim = [s0 * 0.5, s0 * 1.6, -math.pi, math.pi, c0 - 2.0, c0 + 3.0]
    co = ts.coefficients(_values([int(np.prod(shape))], 13, False), shape, lim, periodic=False)
    f, e = _run(lib, spec, x, co, refs=refs)
    eo, fo, _ = _oracle(spec, x, co, refs)
    _close(f, e, eo, fo)
    x2 = x.copy()
    x2[[3, 6, 12]] += box * np.array([1.0, -1.0, 2.0])
    f2, e2 = _run(lib, spec, x2, co, refs=refs)
    assert abs(e - e2) <= 1e-10 * max(abs(e), 1.0)
    assert float(np.abs(f - f2).max()) <= 1e-9 * max(float(np.abs(f).max()), 1.0)


# ---------------------------------------------------------------- 路径 CV 轴(PLUMED PATHMSD s / z,2026-12-16)


def _frames(x, nfr=6, seed=3):
    """N 帧参考:组坐标沿一个随机方向逐帧平移小量并加噪声、各帧再整体转动(使最优叠合有意义)。"""
    rng = np.random.default_rng(seed)
    base = x[GRP]
    dirv = rng.normal(size=(len(GRP), 3)) * 0.05
    out = []
    for k in range(nfr):
        y = base + (k - 2) * dirv + rng.normal(scale=0.01, size=base.shape)
        a = rng.normal(size=3)
        a /= np.linalg.norm(a)
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        th = rng.uniform(0.1, 1.0)
        R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
        out.append(y @ R.T + rng.normal(size=3))
    return np.asarray(out)


def _path_axis(op, sfx, kind, lam):
    op["params"].update({"kind" + sfx: kind, "atoms" + sfx: {"indices": GRP}, "frames_file" + sfx: "unused.npy",
                         "lambda" + sfx: lam})
    return op


def _path_val_grad(x, box, frames, kind, lam):
    from kernelcraft.operators.oracle.cv import _axis_value_grad
    return _axis_value_grad(x, (kind, GRP, 0, 1, 0, 1, {"frames": frames, "lambda": lam}), box)


def _lam(x, box, frames):
    from kernelcraft.operators.oracle.cv import cv_rmsd_value
    d = [cv_rmsd_value(x, GRP, fr, 1, box)[0] for fr in frames]
    return 2.3 / float(np.median(d))


def test_frontend_path_axes():
    codes = lambda ops: {dd.code for dd in fv.validate_spec(_spec(ops)[0], check_files=False)}
    op = _path_axis(_op("a", [("distance", (0, 1), 1.0, 6.0)], 0, [20]), "", "path_s", 30.0)
    assert not codes([op])
    del op["params"]["lambda"]
    assert "KC-P106" in codes([op])


@pytest.mark.parametrize("kind", ["path_s", "path_z"])
def test_path_oracle_grad_vs_fd(kind):
    """oracle 的 ∂s/∂x(各帧最优转动下的解析式)对 s 的中心有限差分(h = 1e-6 nm;舍入误差 ~ε|s|/h ≈ 1e-10|s|)。"""
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    frames = _frames(x)
    lam = _lam(x, box, frames)
    s, G = _path_val_grad(x, box, frames, kind, lam)
    h = 1e-6
    fd = np.zeros_like(G)
    for a in GRP:
        for d in range(3):
            xp, xm = x.copy(), x.copy()
            xp[a, d] += h
            xm[a, d] -= h
            fd[a, d] = (_path_val_grad(xp, box, frames, kind, lam)[0] - _path_val_grad(xm, box, frames, kind, lam)[0]) / (2 * h)
    assert float(np.abs(G - fd).max()) <= 1e-7 * max(float(np.abs(G).max()), 1.0), float(np.abs(G - fd).max())
    assert float(np.abs(G).max()) > 1e-3


@pytest.mark.parametrize("kind", ["path_s", "path_z"])
def test_path_axis_1d(lib, kind):
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    frames = _frames(x)
    lam = _lam(x, box, frames)
    s0, _ = _path_val_grad(x, box, frames, kind, lam)
    lo, hi = (1.0, 6.0) if kind == "path_s" else (s0 * 0.5, s0 * 1.8)
    op = _path_axis(_op("a", [("distance", (0, 1), lo, hi)], 0, [30]), "", kind, lam)
    spec, x = _spec([op])
    refs = {"a": {"": frames}}
    co = ts.coefficients(_values([30], 21, False), [30], [lo, hi], periodic=False)
    f, e = _run(lib, spec, x, co, refs=refs)
    eo, fo, s1 = _oracle(spec, x, co, refs)
    assert abs(s1 - s0) < 1e-12
    _close(f, e, eo, fo)


def test_path_s_z_2d_and_pbc(lib):
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    frames = _frames(x, 8, 5)
    lam = _lam(x, box, frames)
    z0, _ = _path_val_grad(x, box, frames, "path_z", lam)
    op = _op("a", [("distance", (0, 1), 1.0, 8.0), ("distance", (0, 1), z0 * 0.5, z0 * 1.8)], 0, [20, 15])
    _path_axis(op, "", "path_s", lam)
    _path_axis(op, "2", "path_z", lam)
    spec, x = _spec([op])
    refs = {"a": {"": frames, "2": frames}}
    lim = [1.0, 8.0, z0 * 0.5, z0 * 1.8]
    co = ts.coefficients(_values([300], 22, False), [20, 15], lim, periodic=False)
    f, e = _run(lib, spec, x, co, refs=refs)
    eo, fo, _ = _oracle(spec, x, co, refs)
    _close(f, e, eo, fo)
    x2 = x.copy()
    x2[[2, 9, 14]] += box * np.array([-1.0, 1.0, 1.0])
    f2, e2 = _run(lib, spec, x2, co, refs=refs)
    assert abs(e - e2) <= 1e-10 * max(abs(e), 1.0)
    assert float(np.abs(f - f2).max()) <= 1e-9 * max(float(np.abs(f).max()), 1.0)


# ---------------------------------------------------------------- 组心距离轴(com_distance,2026-12-16)
GA, GB = list(range(0, 6)), list(range(10, 18))


def _com_axis(op, sfx, weights_file=None):
    op["params"].update({"kind" + sfx: "com_distance", "atoms" + sfx: {"indices": GA}, "atoms_b" + sfx: {"indices": GB}})
    if weights_file:
        op["params"]["weights_file" + sfx] = weights_file
    return op


def _com_val_grad(x, box, w=None):
    from kernelcraft.operators.oracle.cv import _axis_value_grad
    return _axis_value_grad(x, ("com_distance", GA, 0, 1, 0, 1, {"group_b": GB, "weights": w}), box)


def test_frontend_com_axis():
    codes = lambda ops: {dd.code for dd in fv.validate_spec(_spec(ops)[0], check_files=False)}
    op = _com_axis(_op("a", [("distance", (0, 1), 0.0, 9.0)], 0, [20]), "")
    assert not codes([op])
    del op["params"]["atoms_b"]
    assert "KC-P106" in codes([op])
    op = _com_axis(_op("a", [("torsion", (0, 1, 2, 3), -math.pi, math.pi)], 1, [20]), "")
    assert "KC-P106" in codes([op])                                                          # 不能周期


def test_com_oracle_grad_vs_fd():
    """oracle 的复数步长梯度 vs 中心差分(加权、PBC);组内原子挪整数个盒长时值不变。"""
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    w = np.random.default_rng(4).uniform(1.0, 16.0, size=len(GA) + len(GB))
    s, G = _com_val_grad(x, box, w)
    h, fd = 1e-6, np.zeros_like(x)
    for i in GA + GB:
        for d in range(3):
            xp, xm = x.copy(), x.copy()
            xp[i, d] += h
            xm[i, d] -= h
            fd[i, d] = (_com_val_grad(xp, box, w)[0] - _com_val_grad(xm, box, w)[0]) / (2 * h)
    assert float(np.abs(G - fd).max()) <= 1e-7 * max(float(np.abs(G).max()), 1.0)
    x2 = x.copy()
    x2[[1, 12]] += box * np.array([1.0, -1.0, 2.0])
    assert abs(_com_val_grad(x2, box, w)[0] - s) < 1e-12


@pytest.mark.parametrize("weighted", [False, True])
def test_com_axis_1d_and_pbc(lib, tmp_path, weighted):
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    w = np.random.default_rng(5).uniform(1.0, 16.0, size=len(GA) + len(GB)) if weighted else None
    if weighted:
        np.save(tmp_path / "w.npy", w)
    s0, _ = _com_val_grad(x, box, w)
    lo, hi = s0 * 0.5, s0 * 1.7
    op = _com_axis(_op("a", [("distance", (0, 1), lo, hi)], 0, [30]), "", "w.npy" if weighted else None)
    spec, x = _spec([op])
    co = ts.coefficients(_values([30], 31, False), [30], [lo, hi], periodic=False)
    f, e = _run(lib, spec, x, co, base_dir=str(tmp_path))
    eo, fo, s1 = _oracle(spec, x, co, base_dir=str(tmp_path))
    assert abs(s1 - s0) < 1e-12
    _close(f, e, eo, fo)
    x2 = x.copy()
    x2[[2, 11, 16]] += box * np.array([1.0, 1.0, -1.0])
    f2, e2 = _run(lib, spec, x2, co, base_dir=str(tmp_path))
    assert abs(e - e2) <= 1e-10 * max(abs(e), 1.0)
    assert float(np.abs(f - f2).max()) <= 1e-9 * max(float(np.abs(f).max()), 1.0)


def test_com_distance_2d(lib):
    """组心距离 × 角度(2D,非周期);组 A 与组 B 有重叠原子时力按两组的贡献相加。"""
    global GA, GB
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    ga, gb = GA, GB
    try:
        GA, GB = list(range(0, 8)), list(range(6, 14))                                     # 6、7 两组都有
        s0, _ = _com_val_grad(x, box)
        th = _angle(x, box, (3, 4, 5))
        op = _op("a", [("distance", (0, 1), s0 * 0.4, s0 * 1.8), ("angle", (3, 4, 5), th - 0.6, th + 0.6)], 0, [18, 14])
        _com_axis(op, "")
        spec, x = _spec([op])
        co = ts.coefficients(_values([18 * 14], 32, False), [18, 14], [s0 * 0.4, s0 * 1.8, th - 0.6, th + 0.6],
                             periodic=False)
        f, e = _run(lib, spec, x, co)
        eo, fo, _ = _oracle(spec, x, co)
        _close(f, e, eo, fo)
    finally:
        GA, GB = ga, gb


# ---------------------------------------------------------------- 回转半径轴(gyration,2026-12-16)
GG = list(range(2, 16))


def _gyr_val_grad(x, box, w=None):
    from kernelcraft.operators.oracle.cv import _axis_value_grad
    return _axis_value_grad(x, ("gyration", GG, 0, 1, 0, 1, {"weights": w}), box)


def test_gyration_oracle_grad_vs_fd():
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    w = np.random.default_rng(6).uniform(1.0, 16.0, size=len(GG))
    s, G = _gyr_val_grad(x, box, w)
    h, fd = 1e-6, np.zeros_like(x)
    for i in GG:
        for d in range(3):
            xp, xm = x.copy(), x.copy()
            xp[i, d] += h
            xm[i, d] -= h
            fd[i, d] = (_gyr_val_grad(xp, box, w)[0] - _gyr_val_grad(xm, box, w)[0]) / (2 * h)
    assert float(np.abs(G - fd).max()) <= 1e-7 * max(float(np.abs(G).max()), 1.0)
    X = x[GG].copy()                                    # 直接按定义:组内链式补全后求加权 R_g
    for i in range(1, len(GG)):
        X[i] = X[i - 1] + displacement(x[GG[i]], x[GG[i - 1]], box)
    c = (w[:, None] * X).sum(0) / w.sum()
    assert abs(s - math.sqrt(float((w[:, None] * (X - c) ** 2).sum() / w.sum()))) < 1e-12


@pytest.mark.parametrize("weighted", [False, True])
def test_gyration_axis_1d_and_pbc(lib, tmp_path, weighted):
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    w = np.random.default_rng(7).uniform(1.0, 16.0, size=len(GG)) if weighted else None
    if weighted:
        np.save(tmp_path / "w.npy", w)
    s0, _ = _gyr_val_grad(x, box, w)
    lo, hi = s0 * 0.6, s0 * 1.5
    op = _op("a", [("distance", (0, 1), lo, hi)], 0, [28])
    op["params"].update({"kind": "gyration", "atoms": {"indices": GG}})
    if weighted:
        op["params"]["weights_file"] = "w.npy"
    spec, x = _spec([op])
    co = ts.coefficients(_values([28], 41, False), [28], [lo, hi], periodic=False)
    f, e = _run(lib, spec, x, co, base_dir=str(tmp_path))
    eo, fo, s1 = _oracle(spec, x, co, base_dir=str(tmp_path))
    assert abs(s1 - s0) < 1e-12
    _close(f, e, eo, fo)
    x2 = x.copy()
    x2[[3, 9]] += box * np.array([-1.0, 2.0, 1.0])
    f2, e2 = _run(lib, spec, x2, co, base_dir=str(tmp_path))
    assert abs(e - e2) <= 1e-10 * max(abs(e), 1.0)
    assert float(np.abs(f - f2).max()) <= 1e-9 * max(float(np.abs(f).max()), 1.0)
