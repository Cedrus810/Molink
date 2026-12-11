"""三斜盒(ABI 14,2026-12-09;docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md §2 第 3 条"补宿主边界")。

设备 box = double[6] = {ax, by, cz, bx, cx, cy}(OpenMM 约化形式),kc_min_image 先减 c、再减 b、最后减 a(同 OpenMM)。
判据都沿用已有测试的口径,不新设:
- 单算子 GPU vs numpy oracle:cross_check.compare 相对 1e-10(tests/kernels/test_kernels.py 的 RTOL 及其依据);
- 力区域计划 vs oracle 逐算子之和:能量相对 1e-12、力 1e-10·max(max|F|, 1)(tests/md/test_torsion.py 的判据及其依据);
- numpy oracle vs OpenMM Reference(独立实现的最小镜像):同 test_kernels 的 1e-10;
- 正交盒按 3×3 传入与按 3 个边长传入:逐位相同(非对角元为 0 时每个分量只减自己那一项)。
"""
import copy

import numpy as np
import pytest

from kernelcraft.backends.cuda import binding_table as bt
from kernelcraft.operators import oracle
from kernelcraft.operators.oracle.geometry import displacement
from kernelcraft.verification import systems

RTOL = 1e-10

# 约化形式:|bx|, |cx| ≤ ax/2,|cy| ≤ by/2;最小宽度 cz = 2.0 ≥ 2 × LJ cutoff 0.95
TRI = np.array([[2.2, 0.0, 0.0], [0.7, 2.1, 0.0], [-0.8, 0.6, 2.0]])


def _shift(x, seed, idx=None):
    """把原子整体平移整数个格矢(a、b、c 的组合):周期体系里与原构型等价。"""
    rng = np.random.default_rng(seed)
    x2 = x.copy()
    rows = range(len(x)) if idx is None else idx
    for i in rows:
        x2[i] += rng.integers(-2, 3, size=3) @ TRI
    return x2


# ---------------------------------------------------------------- 无 GPU


def test_pack_box_shapes():
    assert bt.pack_box([1.0, 2.0, 3.0]).tolist() == [1.0, 2.0, 3.0, 0.0, 0.0, 0.0]
    assert bt.pack_box(TRI).tolist() == [2.2, 2.1, 2.0, 0.7, -0.8, 0.6]
    assert bt.pack_box(bt.pack_box(TRI)).tolist() == bt.pack_box(TRI).tolist()
    with pytest.raises(ValueError):
        bt.pack_box([[2.0, 0.1, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]])  # a_y ≠ 0:不是约化形式
    with pytest.raises(ValueError):
        bt.pack_box([1.0, 2.0])


def test_oracle_rect_as_matrix_bitwise():
    rng = np.random.default_rng(1)
    d = rng.uniform(-5, 5, size=(200, 3))
    L = np.array([2.0, 2.5, 3.0])
    assert np.array_equal(displacement(d, 0.0, L), displacement(d, 0.0, np.diag(L)))


def test_oracle_triclinic_lattice_invariance():
    rng = np.random.default_rng(2)
    d = rng.uniform(-1.0, 1.0, size=(200, 3))
    n = rng.integers(-3, 4, size=(200, 3))
    a = displacement(d, 0.0, TRI)
    b = displacement(d + n @ TRI, 0.0, TRI)
    assert float(np.abs(a - b).max()) <= 1e-12


@pytest.mark.parametrize("op_type,params", [
    ("cv_distance_bias", {"i": 3, "j": 40, "k": 50.0, "d0": 0.6}),
    ("harmonic_bond", {"k": 1000.0, "r0": 0.5}),
    ("lj_cutoff", {"epsilon": 0.5, "sigma": 0.3, "cutoff": 0.95}),
])
def test_oracle_vs_openmm_reference(op_type, params):
    """numpy oracle 的三斜最小镜像 vs OpenMM Reference(独立实现)。"""
    pytest.importorskip("openmm")
    from kernelcraft.verification import openmm_oracle
    spec, _m, x, _v, _r = systems.md_system()
    x = _shift(x, 3)
    bonds = spec["system"]["topology"]["bonds"]
    o = oracle.evaluate(op_type, params, x, box=TRI, bonds=bonds)
    r = openmm_oracle.evaluate(op_type, params, x, box=TRI, bonds=bonds)
    assert abs(o["energy"] - r["energy"]) <= RTOL * abs(r["energy"]), (o["energy"], r["energy"])
    assert float(np.abs(o["forces"] - r["forces"]).max()) <= RTOL * float(np.abs(r["forces"]).max())


# ---------------------------------------------------------------- GPU


@pytest.fixture(scope="module")
def lib():
    try:
        return bt.load()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"GPU kernel 不可用:{e}")


SINGLE = [
    ("harmonic_bond", {"k": 1000.0, "r0": 0.5}),
    ("lj_cutoff", {"epsilon": 0.5, "sigma": 0.3, "cutoff": 0.95}),
    ("cv_distance_bias", {"i": 3, "j": 40, "k": 50.0, "d0": 0.6}),
    ("cv_contact_bias", {"group_a": {"indices": list(range(8))}, "group_b": {"indices": list(range(8, 24))},
                         "r0": 0.55, "p": 6, "k": 2.0, "c0": 3.0}),
]


@pytest.mark.parametrize("op_type,params", SINGLE, ids=[s[0] for s in SINGLE])
def test_kernel_vs_oracle_triclinic(lib, op_type, params):
    from kernelcraft.verification import cross_check as cc
    spec, _m, x, _v, _r = systems.md_system()
    x = _shift(x, 4)
    rel = cc.compare(lib, op_type, params, x, box=TRI, bonds=spec["system"]["topology"]["bonds"])
    assert rel
    for k, v in rel.items():
        assert v <= RTOL, (op_type, k, v)


def _region_spec():
    """md64 的键 / LJ / distance / contact + PTP1B C2 形状的 20 个二面角偏置。"""
    from test_torsion import _ops_c2_like  # noqa: PLC0415(同目录;pytest 默认 prepend 导入模式)
    spec, _m, x, _v, refs = systems.cv_md_system(4, 4)
    ops = [o for o in spec["operators"] if o["type"] != "rmsd_observer"] + _ops_c2_like()
    spec["operators"] = ops
    spec["contract"]["operators_declared"] = [o["name"] for o in ops]
    return spec, x


def _oracle_sum(spec, x, box):
    bonds = spec["system"]["topology"]["bonds"]
    e, f = 0.0, np.zeros_like(x)
    for o in spec["operators"]:
        r = oracle.evaluate(o["type"], o["params"], x, box=box, bonds=bonds)
        e += r["energy"]
        f += r["forces"]
    return e, f


def _run(lib, spec, x, box, **kw):
    from kernelcraft.runtime import force_region
    r = force_region.export(copy.deepcopy(spec), **kw)
    return force_region.run(lib, r, x, box)


@pytest.mark.parametrize("kw", [dict(fuse=False), dict(fuse=True), dict(fuse=True, torsion_cse=True)],
                         ids=["unfused", "fused", "fused+cse"])
def test_region_vs_oracle_triclinic(lib, kw):
    spec, x = _region_spec()
    x = _shift(x, 5, idx=[1, 6, 11, 26, 3, 40, 9, 17])  # 二面角中间原子、distance / contact 成员跨格
    f, e = _run(lib, spec, x, TRI, **kw)
    eo, fo = _oracle_sum(spec, x, TRI)
    assert abs(e - eo) <= 1e-12 * max(abs(eo), 1.0), (e, eo)
    assert float(np.abs(f - fo).max()) <= 1e-10 * max(float(np.abs(fo).max()), 1.0), float(np.abs(f - fo).max())
    # 用例确实依赖三斜项:同一坐标按"只取对角"的正交盒算,结果明显不同
    er, _fr = _oracle_sum(spec, x, np.diag(TRI))
    assert abs(er - eo) > 1e-3 * max(abs(eo), 1.0)


def test_region_triclinic_lattice_invariance(lib):
    spec, x = _region_spec()
    f1, e1 = _run(lib, spec, x, TRI, fuse=True, torsion_cse=True)
    f2, e2 = _run(lib, spec, _shift(x, 6), TRI, fuse=True, torsion_cse=True)
    assert abs(e1 - e2) <= 1e-10 * max(abs(e1), 1.0)
    assert float(np.abs(f1 - f2).max()) <= 1e-9 * max(float(np.abs(f1).max()), 1.0)


def test_region_rect_as_matrix_bitwise(lib):
    """正交盒按 3×3 传与按 3 个边长传,设备上的 box 一样(后三项 0),结果逐位相同;两次都与 ABI 13 的正交公式同式。"""
    spec, x = _region_spec()
    L = np.asarray(spec["system"]["box"], dtype=np.float64)
    f1, e1 = _run(lib, spec, x, L, fuse=False)
    f2, e2 = _run(lib, spec, x, np.diag(L), fuse=False)
    assert e1 == e2
    # 力是 double atomicAdd 累加,同一计划连跑两次也可能差末位(test_force_region 的说明),这里只要求能量逐位
    assert float(np.abs(f1 - f2).max()) <= 1e-12 * max(float(np.abs(f1).max()), 1.0)
