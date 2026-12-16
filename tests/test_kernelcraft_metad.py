"""kernelcraft_region 本地 MetaD（TableMetaD，2026-12-16；用户："继续做就行了"）。不用 GPU：Context 用 Reference 平台，
力用假对象记下 setTableValues。查：山丘落在网格上的位置和朝向、周期折回、well-tempered 高度、续跑恢复、HILLS 文件截断。
GPU 端到端（真 MOLINKForce、`molink run` 续跑）在 experiments/2026-12-16_kc_local_metad。"""
import math
import os

import numpy as np
import pytest

mm = pytest.importorskip("openmm")
from molink.forces.entries import kernelcraft_region as kr  # noqa: E402

kr._kernelcraft()
from kernelcraft.runtime import table_spline as ts  # noqa: E402
from molink.forces.entries.kernelcraft_metad import TableMetaD  # noqa: E402


class FakeForce:
    def __init__(self):
        self.tables, self.updates = {}, 0

    def setTableValues(self, i, v):
        self.tables[i] = np.array(v)

    def updateParametersInContext(self, c):
        self.updates += 1


def _context(x):
    s = mm.System()
    for _ in range(len(x)):
        s.addParticle(12.0)
    c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    c.setPositions(np.asarray(x) * mm.unit.nanometer)
    return c


def _dist_inst(nx=41):
    return {"operators": [{"name": "t", "type": "cv_table_bias",
                           "params": {"kind": "distance", "atoms": {"indices": [0, 1]}, "lo": 0.5, "hi": 2.5,
                                      "periodic": 0, "nx": nx, "table": "d"}}]}


def _tors_inst(n=37):
    return {"operators": [{"name": "t", "type": "cv_torsion_table_bias",
                           "params": {"atoms": {"indices": [0, 1, 2, 3]}, "atoms2": {"indices": [1, 2, 3, 4]},
                                      "nx": n, "ny": n, "table": "pp"}}]}


def _chain():
    return np.array([[0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [0.2, 0.14, 0.0], [0.35, 0.16, 0.05], [0.4, 0.3, 0.15]])


def test_1d_hill_and_coefficients(tmp_path):
    f = FakeForce()
    m = TableMetaD({"table": "d", "pace": 10, "height": 2.0, "sigma": [0.1]}, _dist_inst(), str(tmp_path), f, 0)
    c = _context([[0, 0, 0], [1.234, 0, 0]])
    m.start(c, str(tmp_path), 0, None, 10)
    assert not np.any(f.tables[0])                                    # start 上传 0 表
    m.boundary(c, 5)                                                  # 不是 pace 的倍数:不沉积
    assert m.n == 0
    m.boundary(c, 10)
    g = np.linspace(0.5, 2.5, 41)
    want = 2.0 * np.exp(-0.5 * ((g - 1.234) / 0.1) ** 2)
    assert np.allclose(m.V, want, rtol=0, atol=1e-12)
    assert np.array_equal(f.tables[0], ts.coefficients(want, [41], [0.5, 2.5], False))
    assert abs(m.bias_at([1.234]) - 2.0) < 0.02
    rows = open(os.path.join(tmp_path, "metad_d.csv")).read().splitlines()
    assert rows[0] == "step,s0,height" and rows[1].startswith("10,1.234")


def test_2d_orientation_and_periodic_wrap(tmp_path):
    f = FakeForce()
    x = _chain()
    m = TableMetaD({"table": "pp", "pace": 1, "height": 1.0, "sigma": [0.3, 0.3]}, _tors_inst(), str(tmp_path), f, 0)
    c = _context(x)
    m.start(c, str(tmp_path), 0, None, 1)
    s = m.cv(c)
    assert abs(s[0] - s[1]) > 0.5                                     # 两轴值不同,才能看出朝向
    m.boundary(c, 1)
    assert abs(m.bias_at(s) - 1.0) < 0.02 and m.bias_at(s[::-1]) < 0.2
    assert np.array_equal(m.V[:, 0], m.V[:, -1]) and np.array_equal(m.V[0, :], m.V[-1, :])
    # 山丘中心在 ψ ≈ π 附近时,另一侧 −π 处也有山丘(最小镜像)
    m2 = TableMetaD({"table": "pp", "pace": 1, "height": 1.0, "sigma": [0.3, 0.3]}, _tors_inst(), str(tmp_path), f, 0)
    h = m2.hill([0.0, math.pi - 0.05], 1.0)
    assert h[0, 18] == pytest.approx(h[-1, 18], rel=1e-12) and h[0, 18] > 0.9


def test_well_tempered_height(tmp_path):
    f = FakeForce()
    kB = mm.unit.MOLAR_GAS_CONSTANT_R.value_in_unit(mm.unit.kilojoule_per_mole / mm.unit.kelvin)
    m = TableMetaD({"table": "d", "pace": 1, "height": 1.5, "sigma": [0.1], "bias_factor": 8, "temperature": 300},
                   _dist_inst(), str(tmp_path), f, 0)
    c = _context([[0, 0, 0], [1.3, 0, 0]])
    m.start(c, str(tmp_path), 0, None, 1)
    m.boundary(c, 1)
    v1 = m.bias_at([1.3])
    m.boundary(c, 2)
    w2 = float(open(os.path.join(tmp_path, "metad_d.csv")).read().splitlines()[2].split(",")[-1])
    assert w2 == pytest.approx(1.5 * math.exp(-v1 / (kB * 7 * 300)), rel=1e-14)
    assert w2 < 1.5


def test_resume_restores_state_and_truncates_hills(tmp_path):
    f = FakeForce()
    cfg = {"table": "d", "pace": 1, "height": 1.0, "sigma": [0.2]}
    m = TableMetaD(cfg, _dist_inst(), str(tmp_path), f, 0)
    c = _context([[0, 0, 0], [1.0, 0, 0]])
    m.start(c, str(tmp_path), 0, None, 1)
    for st in (1, 2):
        m.boundary(c, st)
    saved = m.state()
    m.boundary(c, 3)                                                  # 这一步之后中断:checkpoint 在第 2 步
    m2 = TableMetaD(cfg, _dist_inst(), str(tmp_path), FakeForce(), 0)
    m2.start(c, str(tmp_path), 2, saved, 1)
    assert m2.n == 2 and np.array_equal(m2.V, saved["V"])
    assert np.array_equal(m2.force.tables[0], ts.coefficients(saved["V"], [41], [0.5, 2.5], False))
    rows = open(os.path.join(tmp_path, "metad_d.csv")).read().splitlines()
    assert [r.split(",")[0] for r in rows[1:]] == ["1", "2"]


def test_bad_config(tmp_path):
    with pytest.raises(ValueError, match="no cv_table_bias"):
        TableMetaD({"table": "zz", "pace": 1, "height": 1.0, "sigma": [0.1]}, _dist_inst(), str(tmp_path), None, 0)
    with pytest.raises(ValueError, match="sigma"):
        TableMetaD({"table": "d", "pace": 1, "height": 1.0, "sigma": [0.1, 0.1]}, _dist_inst(), str(tmp_path), None, 0)
    with pytest.raises(ValueError, match="well-tempered"):
        TableMetaD({"table": "d", "pace": 1, "height": 1.0, "sigma": [0.1], "bias_factor": 5}, _dist_inst(),
                   str(tmp_path), None, 0)
