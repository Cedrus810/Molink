"""cv_torsion_table_bias(ABI 15,2026-12-15;docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md §2 第 2 条"可更新表偏置")。

语义:U = T(φ1) 或 T(φ1, φ2),T 为 [−π, π] 上的周期三次样条 = OpenMM Continuous{1,2}DFunction 的样条
(openmm-ES physics_contract §5 "Table interpolation";系数布局同 openmm-ES ost_geom_bias,runtime/table_spline.py)。
- 样条系数与 OpenMM 原生表函数的一致性:experiments/2026-12-15_kc_table_bias/spline_check.py(Reference 平台 double,
  值差 ≤ 2.2e-14、导数差 ≤ 2.1e-13);这里只在装了 openmm 时对 1D / 2D 周期表各抽查一次(同一判据量级)。
- GPU:kernel 与 oracle(同一样条公式;力是复数步长求导,与 kernel 的解析链式求导不共享公式),判据同 test_torsion:
  能量相对 1e-12,力 max|ΔF| ≤ 1e-10·max(max|F|, 1)。整表替换(Prepared.set_table)后照样对上。
"""
import copy

import numpy as np
import pytest

from kernelcraft.analysis.build import build_step_ir
from kernelcraft.frontends import validate as fv
from kernelcraft.operators.oracle.cv import cv_torsion_table_bias
from kernelcraft.runtime import table_spline as ts
from kernelcraft.verification import systems


def _table_op(name, atoms, nx, atoms2=None, ny=None, table="bias"):
    p = {"atoms": {"indices": list(atoms)}, "nx": nx, "table": table}
    if atoms2 is not None:
        p.update(atoms2={"indices": list(atoms2)}, ny=ny)
    return {"name": name, "type": "cv_torsion_table_bias", "kind": "force_provider", "params": p,
            "inputs": [{"buffer": "positions", "epoch": "t"}],
            "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}


def _tors(name, atoms, at=0.5):
    return {"name": name, "type": "cv_torsion_bias", "kind": "force_provider",
            "params": {"atoms": {"indices": list(atoms)}, "func": "none", "n": 1, "x0": 0.0, "c": 1.0, "k": 10.0,
                       "at": at},
            "inputs": [{"buffer": "positions", "epoch": "t"}],
            "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}


def _spec(ops):
    spec, m, x, v, refs = systems.cv_md_system(0, 0)
    spec["operators"] = list(ops)
    spec["contract"]["operators_declared"] = [o["name"] for o in ops]
    return spec, x


def _periodic_values(shape, seed):
    rng = np.random.default_rng(seed)
    if len(shape) == 1:
        v = rng.normal(size=shape[0]) * 5
        v[-1] = v[0]
        return v
    V = rng.normal(size=(shape[1], shape[0])) * 5
    V[:, -1] = V[:, 0]
    V[-1, :] = V[0, :]
    return V.ravel()


PHI_PSI = ((0, 1, 2, 3), (1, 2, 3, 4))   # 共用 3 个原子,像 φ / ψ


# ---------------------------------------------------------------- 无 GPU


def test_frontend():
    codes = lambda ops: {dd.code for dd in fv.validate_spec(_spec(ops)[0], check_files=False)}
    assert not codes([_table_op("t", (0, 1, 2, 3), 24)])
    assert not codes([_table_op("t", *PHI_PSI[:1], 13, atoms2=PHI_PSI[1], ny=9)])
    assert "KC-P106" in codes([{**_table_op("t", (0, 1, 2, 3), 24), "params": {
        "atoms": {"indices": [0, 1, 2, 3]}, "atoms2": {"indices": [1, 2, 3, 4]}, "nx": 24, "table": "bias"}}])
    assert "KC-P108" in codes([_table_op("t", (0, 1, 1, 3), 24)])
    assert "KC-P106" in codes([_table_op("t", (0, 1, 2, 3), 2)])
    assert "KC-P106" in codes([_table_op("t", (0, 1, 2, 3), 24, table="a b")])


def test_not_fused_and_mixed_plan():
    from kernelcraft.analysis import fusion
    spec, _ = _spec([_tors("a", (5, 6, 7, 8)), _tors("b", (9, 10, 11, 12)), _table_op("t", (0, 1, 2, 3), 24)])
    fp = fusion.propose(build_step_ir(spec))
    assert all("cv_torsion_table_bias" not in g["types"] for g in fp["accepted"])


def test_coefficient_count_and_periodic_check():
    assert ts.n_coefficients([24]) == 48 and ts.n_coefficients([13, 9]) == 16 * 12 * 8
    with pytest.raises(ValueError):
        ts.coefficients(np.arange(24.0), [24])   # 周期轴首尾不等


def test_spline_vs_openmm():
    mm = pytest.importorskip("openmm")
    plat = mm.Platform.getPlatformByName("Reference")
    rng = np.random.default_rng(3)
    for shape in ([24], [13, 9]):
        v = _periodic_values(shape, 7)
        co = ts.coefficients(v, shape)
        if len(shape) == 1:
            fn = mm.Continuous1DFunction(list(v), -np.pi, np.pi, True)
        else:
            fn = mm.Continuous2DFunction(shape[0], shape[1], list(v), -np.pi, np.pi, -np.pi, np.pi, True)
        f = mm.CustomCompoundBondForce(1, "tab(x1)" if len(shape) == 1 else "tab(x1, y1)")
        f.addTabulatedFunction("tab", fn)
        f.addBond([0], [])
        s = mm.System()
        s.addParticle(1.0)
        s.addForce(f)
        c = mm.Context(s, mm.VerletIntegrator(1e-3), plat)
        for p in rng.uniform(-5, 5, size=(20, 2)):
            c.setPositions([[p[0], p[1], 0.0]])
            e = c.getState(getEnergy=True).getPotentialEnergy()._value
            assert abs(ts.evaluate(co, shape, p[:len(shape)]) - e) <= 1e-12 * max(1.0, np.abs(v).max())


# ---------------------------------------------------------------- GPU


@pytest.fixture(scope="module")
def lib():
    from kernelcraft.backends.cuda import binding_table as bt
    try:
        return bt.load()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"GPU kernel 不可用:{e}")


def _check(lib, spec, x, coeffs_by_table, shape_of, sets_of, fuse=False, other=()):
    from kernelcraft.operators import oracle
    from kernelcraft.runtime import force_region
    r = force_region.export(copy.deepcopy(spec), fuse=fuse)
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    f, e = force_region.run(lib, r, x, box, tables=coeffs_by_table)
    eo, fo = 0.0, np.zeros_like(x)
    for o in spec["operators"]:
        if o["type"] == "cv_torsion_table_bias":
            ee, ff, _ = cv_torsion_table_bias(x, sets_of[o["name"]], shape_of[o["name"]],
                                              coeffs_by_table[o["params"]["table"]], box)
        else:
            res = oracle.evaluate(o["type"], o["params"], x, box=box)
            ee, ff = res["energy"], res["forces"]
        eo += ee
        fo += ff
    assert abs(e - eo) <= 1e-12 * max(abs(eo), 1.0), (e, eo)
    assert float(np.abs(f - fo).max()) <= 1e-10 * max(float(np.abs(fo).max()), 1.0), float(np.abs(f - fo).max())
    assert float(np.abs(fo).max()) > 1.0
    return r, e


@pytest.mark.parametrize("dim", [1, 2])
def test_region_vs_oracle_and_table_swap(lib, dim):
    shape = [24] if dim == 1 else [13, 9]
    op = _table_op("t", PHI_PSI[0], shape[0], *( (PHI_PSI[1], shape[1]) if dim == 2 else ()))
    spec, x = _spec([op])
    sets = {"t": [list(PHI_PSI[0])] + ([list(PHI_PSI[1])] if dim == 2 else [])}
    shapes = {"t": shape}
    r, e1 = _check(lib, spec, x, {"bias": ts.coefficients(_periodic_values(shape, 1), shape)}, shapes, sets)
    assert r["tables"]["bias"]["count"] == ts.n_coefficients(shape)
    assert r["explain"]["tables"] == {"bias": ts.n_coefficients(shape)}
    _r, e2 = _check(lib, spec, x, {"bias": ts.coefficients(_periodic_values(shape, 2), shape)}, shapes, sets)
    assert e1 != e2   # 换表确实生效


def test_angle_near_pi_and_pbc(lib):
    """把第 4 个原子绕 b1 转到 φ ≈ ±π 两侧,再把中间原子平移整数个盒长:都与 oracle 对上(格子跨周期边界)。"""
    shape = [24]
    spec, x = _spec([_table_op("t", (0, 1, 2, 3), 24)])
    box = np.asarray(spec["system"]["box"], dtype=np.float64)
    from kernelcraft.operators.oracle.cv import torsion_angle
    co = {"bias": ts.coefficients(_periodic_values(shape, 4), shape)}
    for target in (np.pi - 1e-3, -np.pi + 1e-3):
        x2 = x.copy()
        b1 = x2[2] - x2[1]
        k = b1 / np.linalg.norm(b1)
        rot = target - torsion_angle(x2, (0, 1, 2, 3), box)
        v = x2[3] - x2[2]  # Rodrigues 绕 k 转 rot
        x2[3] = x2[2] + v * np.cos(rot) + np.cross(k, v) * np.sin(rot) + k * np.dot(k, v) * (1 - np.cos(rot))
        assert abs(torsion_angle(x2, (0, 1, 2, 3), box) - target) < 1e-9
        _check(lib, spec, x2, co, {"t": shape}, {"t": [[0, 1, 2, 3]]})
        x3 = x2.copy()
        x3[[1, 2]] += box * np.array([1.0, -2.0, 1.0])
        _check(lib, spec, x3, co, {"t": shape}, {"t": [[0, 1, 2, 3]]})


def test_fused_plan_with_table(lib):
    shape = [13, 9]
    spec, x = _spec([_tors("a", (5, 6, 7, 8)), _tors("b", (9, 10, 11, 12), at=-2.0),
                     _table_op("t", PHI_PSI[0], 13, PHI_PSI[1], 9)])
    r, _ = _check(lib, spec, x, {"bias": ts.coefficients(_periodic_values(shape, 5), shape)}, {"t": shape},
                  {"t": [list(PHI_PSI[0]), list(PHI_PSI[1])]}, fuse=True)
    names = [d["op_name"] for d in r["launches"]]
    assert "kc_tpl_torsion_batch" in names and "cv_torsion_table_bias" in names


def test_module_plan_text_role(tmp_path):
    from kernelcraft.runtime import force_region
    spec, _ = _spec([_table_op("t", (0, 1, 2, 3), 24)])
    r = force_region.export(copy.deepcopy(spec), fuse=False)
    p = tmp_path / "plan.txt"
    force_region.write_module_plan(r, p)
    rows = [ln for ln in p.read_text().splitlines() if ln.startswith("table:")]
    assert len(rows) == 1 and rows[0].split()[:2] == ["table:bias", str(8 * 48)]
