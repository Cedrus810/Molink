"""cv_bias(ABI 15,2026-12-16;用户:"继续做就行了"):七种 CV 上的 harmonic / upper_wall / lower_wall
(openmm-ES physics_contract §2;d = s − at,二面角折回)。

判据同 test_table_bias:kernel vs oracle 能量相对 1e-12,力 ≤ 1e-10·max(max|F|, 1)。CV 的值与梯度在 oracle 里与
cv_table_bias 共用(_axis_value_grad,已有有限差分 / 复数步长核对)。另查:墙不起作用时能量与力恰为 0;二面角 at 在
±π 附近时差值折回;harmonic 二面角与 cv_torsion_bias 一致;κ / at 可绑定全局参数。
"""
import copy
import math

import numpy as np
import pytest

from kernelcraft.frontends import validate as fv
from kernelcraft.lowering import templates as tpl
from kernelcraft.operators.oracle.cv import cv_bias
from kernelcraft.verification import systems

GRP = list(range(0, 16))


def _spec(ops):
    spec, m, x, v, refs = systems.cv_md_system(0, 0)
    spec["operators"] = list(ops)
    spec["contract"]["operators_declared"] = [o["name"] for o in ops]
    return spec, x


def _op(name, kind, func, k, at, **extra):
    p = {"kind": kind, "func": func, "k": k, "at": at}
    p.update(extra)
    return {"name": name, "type": "cv_bias", "kind": "force_provider", "params": p,
            "inputs": [{"buffer": "positions", "epoch": "t"}],
            "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}


def _ref(x, seed=0):
    rng = np.random.default_rng(seed)
    y = x[GRP] + rng.normal(scale=0.06, size=(len(GRP), 3))
    a = rng.normal(size=3)
    a /= np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return y @ (np.eye(3) + np.sin(0.6) * K + (1 - np.cos(0.6)) * K @ K).T + np.array([0.2, -0.4, 0.9])


def _frames(x, nfr=5, seed=3):
    rng = np.random.default_rng(seed)
    dirv = rng.normal(size=(len(GRP), 3)) * 0.05
    return np.asarray([x[GRP] + (k - 2) * dirv + rng.normal(scale=0.01, size=(len(GRP), 3)) for k in range(nfr)])


CASES = {
    "torsion": dict(atoms={"indices": [0, 1, 2, 3]}),
    "distance": dict(atoms={"indices": [2, 7]}),
    "angle": dict(atoms={"indices": [3, 4, 5]}),
    "rmsd": dict(atoms={"indices": GRP}, ref_file="unused.npy"),
    "coordination": dict(atoms={"indices": list(range(0, 8))}, atoms_b={"indices": list(range(5, 20))}, r0=0.35, p=6),
    "path_s": dict(atoms={"indices": GRP}, frames_file="unused.npy", **{"lambda": 40.0}),
    "com_distance": dict(atoms={"indices": list(range(0, 6))}, atoms_b={"indices": list(range(10, 18))}),
    "gyration": dict(atoms={"indices": list(range(2, 16))}),
}


def _refs_for(kind, x):
    if kind == "rmsd":
        return {"b": {"": _ref(x)}}
    if kind == "path_s":
        return {"b": {"": _frames(x)}}
    return None


def _axis(op, refs):
    q = {k: v for k, v in op["params"].items() if k not in ("func", "k", "at", "exp", "eps", "offset")}
    q.update(lo=0.0, hi=1.0)
    (ax,) = tpl.table_axes(q, refs=(refs or {}).get(op["name"]))
    return ax


def test_frontend():
    codes = lambda ops: {dd.code for dd in fv.validate_spec(_spec(ops)[0], check_files=False)}
    assert not codes([_op("b", "distance", "harmonic", 100.0, 0.5, **CASES["distance"])])
    assert "KC-P106" in codes([_op("b", "distance", "spring", 100.0, 0.5, **CASES["distance"])])
    assert "KC-P108" in codes([_op("b", "angle", "harmonic", 100.0, 0.5, atoms={"indices": [1, 2]})])
    assert "KC-P106" in codes([_op("b", "rmsd", "harmonic", 100.0, 0.5, atoms={"indices": GRP})])   # 缺 ref_file


@pytest.fixture(scope="module")
def lib():
    from kernelcraft.backends.cuda import binding_table as bt
    try:
        return bt.load()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"GPU kernel 不可用:{e}")


def _run(lib, spec, x, refs=None, **kw):
    from kernelcraft.runtime import force_region
    r = force_region.export(copy.deepcopy(spec), refs=refs, **kw)
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    f, e = force_region.run(lib, r, x, box)
    return r, f, e


def _close(f, e, eo, fo):
    assert abs(e - eo) <= 1e-12 * max(abs(eo), 1.0), (e, eo)
    assert float(np.abs(f - fo).max()) <= 1e-10 * max(float(np.abs(fo).max()), 1.0), float(np.abs(f - fo).max())


@pytest.mark.parametrize("kind", list(CASES))
@pytest.mark.parametrize("func", ["harmonic", "upper_wall", "lower_wall"])
def test_kinds_funcs(lib, kind, func):
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    refs = _refs_for(kind, x)
    probe = _op("b", kind, "harmonic", 1.0, 0.0, **CASES[kind])
    s0, _ = __import__("kernelcraft.operators.oracle.cv", fromlist=["_axis_value_grad"])._axis_value_grad(
        x, _axis(probe, refs), box)
    scale = 0.3 * max(abs(s0), 0.1)
    at = {"harmonic": s0 + scale, "upper_wall": s0 - scale, "lower_wall": s0 + scale}[func]  # 墙起作用
    op = _op("b", kind, func, 50.0, at, **CASES[kind], **({"exp": 4, "eps": 0.7, "offset": 0.05 * scale}
                                                       if func != "harmonic" else {}))
    spec, x = _spec([op])
    _r, f, e = _run(lib, spec, x, refs)
    p = op["params"]
    eo, fo, s1 = cv_bias(x, _axis(op, refs), func, p["k"], p["at"], p.get("exp", 2), p.get("eps", 1.0),
                         p.get("offset", 0.0), box)
    assert abs(s1 - s0) < 1e-12
    _close(f, e, eo, fo)
    assert eo > 0 and float(np.abs(fo).max()) > 1e-6


def test_wall_inactive_is_zero(lib):
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    from kernelcraft.operators.oracle.geometry import displacement, norm
    d0 = float(norm(displacement(x[7], x[2], box)))
    spec, x = _spec([_op("b", "distance", "upper_wall", 50.0, d0 + 0.2, **CASES["distance"])])
    _r, f, e = _run(lib, spec, x)
    assert e == 0.0 and not np.any(f)


def test_torsion_wrap_and_match_torsion_bias(lib):
    """at 取在 ±π 附近:差值折回;harmonic 二面角与 cv_torsion_bias(func none)在判据内一致。"""
    for at in (3.1, -3.1):
        spec, x = _spec([_op("b", "torsion", "harmonic", 20.0, at, **CASES["torsion"])])
        _r, f1, e1 = _run(lib, spec, x)
        tb = {"name": "t", "type": "cv_torsion_bias", "kind": "force_provider",
              "params": {"atoms": {"indices": [0, 1, 2, 3]}, "func": "none", "n": 1, "x0": 0.0, "c": 1.0, "k": 20.0,
                         "at": at},
              "inputs": [{"buffer": "positions", "epoch": "t"}],
              "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}
        spec2, _ = _spec([tb])
        _r, f2, e2 = _run(lib, spec2, x)
        _close(f1, e1, e2, f2)
        assert e1 < 0.5 * 20.0 * math.pi ** 2


def test_global_binding(lib):
    spec, x = _spec([_op("b", "distance", "harmonic", 100.0, 0.5, **CASES["distance"])])
    r, _f, _e = _run(lib, spec, x, globals_map={"b.k": "bk", "b.at": "bat"})
    assert r["globals"] == ["bk", "bat"]
    assert sorted((q["param"], q["default"]) for q in r["params"]) == [("b.at", 0.5), ("b.k", 100.0)]
