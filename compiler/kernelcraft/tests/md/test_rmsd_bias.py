"""cv_rmsd_bias(ABI 15,2026-12-15;用户:"我们今天和明天主要工作是增加功能")。

CV = openmm-ES physics_contract §1.2 的 rmsd(type optimal、align = displace 等权、PBC 链式补全)。
- oracle 的力(最优转动下的解析梯度)对 oracle 能量的中心有限差分(h = 1e-6 nm):截断误差 ~h²·|E'''| 远小于
  舍入误差 ~ε·|E|/h ≈ 1e-10·|E|,判据 1e-7·max(max|F|, 1)(比舍入估计宽约 1000 倍);
- GPU kernel(Horn 四元数)对 oracle(SVD,不共享代码):能量相对 1e-12,力 ≤ 1e-10·max(max|F|, 1)(同 test_torsion);
- 组跨盒(部分组原子平移整数个盒长)结果不变;squared;全局参数绑定 k / at 进计划。
"""
import copy

import numpy as np
import pytest

from kernelcraft.frontends import validate as fv
from kernelcraft.operators.oracle.cv import cv_rmsd_bias
from kernelcraft.verification import systems

GROUP = list(range(0, 20))


def _ref(x, seed=0):
    """参考结构:组坐标加噪声,再整体转动、平移(RMSD 约 0.1 nm)。"""
    rng = np.random.default_rng(seed)
    y = x[GROUP] + rng.normal(scale=0.08, size=(len(GROUP), 3))
    a = rng.normal(size=3)
    a /= np.linalg.norm(a)
    th = 0.7
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
    return y @ R.T + np.array([0.3, -1.2, 0.5])


def _op(name, ref_file="ref.npy", k=500.0, at=0.05, squared=None):
    p = {"group": {"indices": GROUP}, "ref_file": ref_file, "k": k, "at": at}
    if squared is not None:
        p["squared"] = squared
    return {"name": name, "type": "cv_rmsd_bias", "kind": "force_provider", "params": p,
            "inputs": [{"buffer": "positions", "epoch": "t"}],
            "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}


def _spec(ops):
    spec, m, x, v, refs = systems.cv_md_system(0, 0)
    spec["operators"] = list(ops)
    spec["contract"]["operators_declared"] = [o["name"] for o in ops]
    return spec, x


def test_frontend():
    codes = lambda ops: {dd.code for dd in fv.validate_spec(_spec(ops)[0], check_files=False)}
    assert not codes([_op("r")])
    assert "KC-P106" in codes([_op("r", k=-1.0)])
    assert "KC-P106" in codes([_op("r", squared=2)])


@pytest.mark.parametrize("squared", [0, 1])
def test_oracle_force_vs_fd(squared):
    spec, x = _spec([])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    ref = _ref(x)
    e, f, s = cv_rmsd_bias(x, GROUP, ref, 500.0, 0.05, squared, box)
    h = 1e-6
    fd = np.zeros_like(f)
    for a in GROUP:
        for d in range(3):
            xp, xm = x.copy(), x.copy()
            xp[a, d] += h
            xm[a, d] -= h
            fd[a, d] = -(cv_rmsd_bias(xp, GROUP, ref, 500.0, 0.05, squared, box)[0] -
                         cv_rmsd_bias(xm, GROUP, ref, 500.0, 0.05, squared, box)[0]) / (2 * h)
    assert float(np.abs(f - fd).max()) <= 1e-7 * max(float(np.abs(f).max()), 1.0), float(np.abs(f - fd).max())
    assert float(np.abs(f).max()) > 1.0


# ---------------------------------------------------------------- GPU


@pytest.fixture(scope="module")
def lib():
    from kernelcraft.backends.cuda import binding_table as bt
    try:
        return bt.load()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"GPU kernel 不可用:{e}")


def _run(lib, spec, x, ref, **kw):
    from kernelcraft.runtime import force_region
    (o,) = spec["operators"]
    r = force_region.export(copy.deepcopy(spec), refs={o["name"]: ref}, **kw)
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    f, e = force_region.run(lib, r, x, box)
    return r, f, e


@pytest.mark.parametrize("squared", [0, 1])
def test_region_vs_oracle(lib, squared):
    spec, x = _spec([_op("r", squared=squared)])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    ref = _ref(x)
    _r, f, e = _run(lib, spec, x, ref)
    eo, fo, _s = cv_rmsd_bias(x, GROUP, ref, 500.0, 0.05, squared, box)
    assert abs(e - eo) <= 1e-12 * max(abs(eo), 1.0), (e, eo)
    assert float(np.abs(f - fo).max()) <= 1e-10 * max(float(np.abs(fo).max()), 1.0), float(np.abs(f - fo).max())
    assert float(np.abs(fo).max()) > 1.0


def test_group_across_box(lib):
    spec, x = _spec([_op("r")])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    ref = _ref(x)
    _r, f1, e1 = _run(lib, spec, x, ref)
    x2 = x.copy()
    x2[[3, 4, 11, 17]] += box * np.array([1.0, -2.0, 1.0])   # 组内部分原子挪整数个盒长:链式补全后不变
    _r, f2, e2 = _run(lib, spec, x2, ref)
    assert abs(e1 - e2) <= 1e-10 * max(abs(e1), 1.0)
    assert float(np.abs(f1 - f2).max()) <= 1e-9 * max(float(np.abs(f1).max()), 1.0)


def test_global_binding_in_plan(lib):
    spec, x = _spec([_op("r")])
    r, _f, _e = _run(lib, spec, x, _ref(x), globals_map={"r.k": "rmsd_k", "r.at": "rmsd_at"})
    assert r["globals"] == ["rmsd_k", "rmsd_at"]
    assert sorted((q["param"], q["default"]) for q in r["params"]) == [("r.at", 0.05), ("r.k", 500.0)]
