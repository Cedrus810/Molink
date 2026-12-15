"""SegmentRunner 的本地表方法(local_tables,2026-12-15;docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md §2 第 2 条):
边界上沉积山丘 → set_table 提交;表与方法状态随 checkpoint 存(tables_<step>.npz),续跑时恢复。

夹具:8 粒子真空链(Reference 平台 + Verlet,同输入同调用序列逐位可复现),CV = 0-1 距离;表 = CustomCVForce 里的
Continuous1DFunction(非周期,[0.05, 0.6] nm,40 个节点),山丘为高斯。判据:
- 不传 local_tables 时 state.json 里没有 "local" 块(旧行为不变,其余回归由现有测试覆盖);
- 每个边界版本 +1,bias_versions.jsonl 记表的大小;
- 一口气跑 600 步 == 先跑 300 步(checkpoint)再新建 Context 续跑到 600 步:colvar.dat 逐字相同,最终表逐位相同;
- 表确实在起作用:有表与无表的轨迹不同。
"""
import json
import os

import numpy as np
import openmm as mm
import openmm.unit as u

from molink.runtime.segment import SegmentRunner

from helpers import N_SYSTEM

GRID = np.linspace(0.05, 0.6, 40)


def _context():
    system = mm.System()
    for _ in range(N_SYSTEM):
        system.addParticle(12.0 * u.dalton)
    bonds = mm.HarmonicBondForce()
    for i in range(N_SYSTEM - 1):
        bonds.addBond(i, i + 1, 0.15, 2000.0)
    system.addForce(bonds)
    cv = mm.CustomCVForce("tab(d)")
    dist = mm.CustomBondForce("r")
    dist.addBond(0, 1, [])
    cv.addCollectiveVariable("d", dist)
    cv.addTabulatedFunction("tab", mm.Continuous1DFunction(list(np.zeros(len(GRID))), GRID[0], GRID[-1], False))
    system.addForce(cv)
    pos = np.array([[0.15 * i, 0.02 * (i % 2), 0.0] for i in range(N_SYSTEM)])
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300.0, 7)
    return ctx, cv


class Target:
    def __init__(self, cv):
        self.cv, self.tables = cv, {"metad": np.zeros(len(GRID))}

    def parameters(self, context):
        return {}

    def set_parameters(self, context, values):
        pass

    def set_table(self, context, name, values):
        v = np.array(values, dtype=np.float64)
        self.cv.getTabulatedFunction(0).setFunctionParameters(list(v), GRID[0], GRID[-1])
        self.cv.updateParametersInContext(context)
        self.tables[name] = v


class Readout:
    cv_names, cv_units = ["d"], ["nm"]

    def values_from_state(self, state):
        x = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        return [float(np.linalg.norm(np.asarray(x[1]) - np.asarray(x[0])))]


class Ident:
    def identity_sections(self):
        return {"cvs": ["d"], "biases": {"kind": "local_metad_test"}}


class Hills:
    """边界上在当前 CV 处加一个高斯(高度 0.5 kJ/mol,宽 0.03 nm);状态 = 网格值与山丘数。"""

    def __init__(self):
        self.grid, self.n = np.zeros(len(GRID)), 0

    def tables(self, step, cv):
        self.grid = self.grid + 0.5 * np.exp(-0.5 * ((GRID - cv[0]) / 0.03) ** 2)
        self.n += 1
        return {"metad": self.grid}

    def state(self):
        return {"grid": self.grid, "n": self.n}

    def load(self, st):
        self.grid, self.n = np.array(st["grid"]), int(st["n"])


def _run(outdir, total, local=True):
    ctx, cv = _context()
    tgt = Target(cv)
    r = SegmentRunner(ctx, tgt, Readout(), Ident(), 50, outdir, checkpoint_every=2,
                      local_tables=Hills() if local else None, async_checkpoint=False, log=lambda m: None)
    r.run(total)
    return tgt


def test_local_tables_resume_bitwise(tmp_path):
    a, b = str(tmp_path / "cont"), str(tmp_path / "split")
    t_cont = _run(a, 600)
    _run(b, 300)
    st = json.load(open(os.path.join(b, "state.json")))
    assert st["step"] == 300 and st["local"]["tables_file"] == "tables_300.npz"
    assert os.path.exists(os.path.join(b, "tables_300.npz"))
    t_split = _run(b, 600)   # 新 Context(表为全 0)从 checkpoint 续跑:表与山丘数都要恢复
    assert open(os.path.join(a, "colvar.dat")).read() == open(os.path.join(b, "colvar.dat")).read()
    assert np.array_equal(t_cont.tables["metad"], t_split.tables["metad"])
    vers = [json.loads(ln) for ln in open(os.path.join(a, "bias_versions.jsonl"))]
    assert [v["version"] for v in vers] == list(range(13))   # 版本 0 + 12 个边界
    assert vers[-1]["tables"] == {"metad": {"n": len(GRID)}}
    assert open(os.path.join(a, "bias_versions.jsonl")).read() == open(os.path.join(b, "bias_versions.jsonl")).read()


def test_without_local_tables_unchanged(tmp_path):
    a, c = str(tmp_path / "plain"), str(tmp_path / "metad")
    _run(a, 200, local=False)
    st = json.load(open(os.path.join(a, "state.json")))
    assert "local" not in st and not any(f.startswith("tables_") for f in os.listdir(a))
    _run(c, 200)
    ca, cc = (open(os.path.join(d, "colvar.dat")).read().splitlines() for d in (a, c))
    assert ca[:2] == cc[:2] and ca[-1] != cc[-1]   # 第一个边界之前相同,之后表起作用
