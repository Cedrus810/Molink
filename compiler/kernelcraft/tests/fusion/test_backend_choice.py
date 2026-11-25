"""力区域三方选择(M-D 第二段 D4,docs/PLAN_2026-11-22_MD2_FOUNDATION.md):KERNELCRAFT 融合 / 不融合 / 备选后端。
常数是假定值(181 的两点常数表 + 假定的空区域标定),只检验选择逻辑与固定开销的计入方式;实测数字的结论另报(5090)。无 GPU。"""
import copy

import pytest

from kernelcraft.analysis import cost, fusion
from kernelcraft.analysis.build import build_step_ir
from kernelcraft.runtime import force_region
from kernelcraft.verification import systems

from fusion.test_cost import CONSTS  # noqa: E402

N = 23558  # DHFR
REGION = {"points": [[1000, 4.0], [23558, 5.0], [262144, 20.0]]}


def _consts(region=True):
    c = copy.deepcopy(CONSTS)
    if region:
        c["region"] = copy.deepcopy(REGION)
    return c


def _spec(k):
    """k/2 个 distance + k/2 个 3×3 contact,N = DHFR 原子数(只用于尺寸,不运行)。"""
    spec, *_ = systems.cv_md_system(k // 2, k // 2)
    spec["operators"] = [o for o in spec["operators"] if o["type"] in ("cv_distance_bias", "cv_contact_bias")]
    spec["contract"]["operators_declared"] = [o["name"] for o in spec["operators"]]
    spec["system"]["n_particles"] = N
    return spec


def _choose(k, alternatives, consts=None, overhead=4.4):
    ir = build_step_ir(_spec(k))
    model = cost.Model(consts or _consts())
    sel = cost.select(ir, fusion.propose(ir), model)
    return cost.choose_backend(model, ir, sel, N, overhead, alternatives)


def test_region_fixed_interp():
    assert cost.region_fixed(_consts(), 23558) == pytest.approx(5.0)
    assert cost.region_fixed(_consts(), 500) == pytest.approx(4.0)       # 最小点以下取最小点
    assert cost.region_fixed(_consts(False), 23558) is None


def test_fixed_overhead_added_to_both_kernelcraft_options():
    r = _choose(2, {})
    ir = build_step_ir(_spec(2))
    model = cost.Model(_consts())
    sel = cost.select(ir, fusion.propose(ir), model)
    assert r["options_us"]["kernelcraft:fused"] == pytest.approx(cost.predict_region(model, ir, sel) + 5.0 + 4.4)
    assert r["options_us"]["kernelcraft:unfused"] == pytest.approx(cost.predict_region(model, ir, None) + 5.0 + 4.4)
    assert r["fixed_us"] == {"region": pytest.approx(5.0), "module_overhead": 4.4}
    assert r["missing"] == []


def test_few_cvs_pick_alternative_many_pick_fused():
    # 备选后端按"每个 CV 约 12 µs"假定(M-D 第 3 步 5090 上 OpenMM 原生 32 个 CV +391 µs 的量级)
    few = _choose(2, {"openmm_native": 5.3})
    many = _choose(32, {"openmm_native": 391.0})
    assert few["chosen"] == "openmm_native", few
    assert many["chosen"] == "kernelcraft:fused", many
    assert many["options_us"]["kernelcraft:fused"] < many["options_us"]["kernelcraft:unfused"]


def test_missing_region_reported():
    r = _choose(8, {"openmm_native": 60.0}, consts=_consts(False))
    assert any("region_fixed" in m for m in r["missing"])
    assert "预测不完整" in r["why"]


def test_callable_alternative():
    r = _choose(4, {"own_module": lambda ir: 1.0})
    assert r["options_us"]["own_module"] == 1.0 and r["chosen"] == "own_module"


def test_export_reports_choice_only_when_asked():
    spec = _spec(8)
    a = force_region.export(copy.deepcopy(spec), fuse=True, cost_consts=_consts())
    assert "backend_choice" not in a["explain"]
    b = force_region.export(copy.deepcopy(spec), fuse=True, cost_consts=_consts(),
                            alternatives={"openmm_native": 60.0}, module_overhead_us=4.4)
    assert set(b["explain"]["backend_choice"]["options_us"]) == {"kernelcraft:fused", "kernelcraft:unfused",
                                                                   "openmm_native"}
    assert a["launches"] == b["launches"] and a["slots"] == b["slots"]


# ---- D5:信息不够才自跑 benchmark(判据逻辑;实测路径在 GPU 冒烟里)
from kernelcraft.runtime import region_bench  # noqa: E402


def _with_checks(err):
    c = _consts()
    c["kernels"]["s"]["check"] = [{"rel_err": err}, {"rel_err": -err / 2}]
    return c


def test_calibration_error():
    assert region_bench.calibration_error(_consts()) is None
    assert region_bench.calibration_error(_with_checks(0.05)) == pytest.approx(0.05)


def test_needs_benchmark_triggers():
    base = {"missing": [], "options_us": {"a": 10.0, "b": 20.0}}
    assert region_bench.needs_benchmark(base, _with_checks(0.05)) == []
    close = {"missing": [], "options_us": {"a": 10.0, "b": 10.3}}
    assert any("小于标定误差" in w for w in region_bench.needs_benchmark(close, _with_checks(0.05)))
    assert any("标定误差未知" in w for w in region_bench.needs_benchmark(base, _consts()))
    miss = {"missing": ["region_fixed(没有空区域标定)"], "options_us": {"a": 10.0, "b": 20.0}}
    assert region_bench.needs_benchmark(miss, _with_checks(0.05)) == ["region_fixed(没有空区域标定)"]


def test_module_plan_explain_section(tmp_path):
    r = force_region.export(copy.deepcopy(_spec(4)), fuse=True)
    p0, p1 = tmp_path / "a.txt", tmp_path / "b.txt"
    force_region.write_module_plan(r, p0)
    assert "\nexplain " not in p0.read_text()
    r["explain_lines"] = ["backend decision (model): kernelcraft:fused", "line\ntwo"]
    force_region.write_module_plan(r, p1)
    t0, t1 = p0.read_text(), p1.read_text()
    assert t1.startswith(t0) and t1[len(t0):] == "explain 2\nbackend decision (model): kernelcraft:fused\nline two\n"


class _FakeHarness:
    """decide 的 OpenMM 实测分支:不建 Context,按名字返回固定的每步附加 µs。"""

    def __init__(self, costs):
        self.costs, self.seen = costs, None

    def kernelcraft_forces(self, region, tag):
        return [("kc", tag, len(region["launches"]))]

    def step_costs(self, candidates, steps=500, rounds=3, warmup=200):
        self.seen = sorted(candidates)
        return {**{k: self.costs[k] for k in candidates}, "_base_us": 280.0, "_seconds": 0.1}


def test_decide_measures_all_candidates_in_openmm():
    h = _FakeHarness({"kernelcraft:fused": 27.0, "kernelcraft:unfused": 31.0, "openmm_native": 24.0})
    region, dec = region_bench.decide(None, _spec(2), _with_checks(0.05), force_benchmark=True, harness=h,
                                      alternative_forces={"openmm_native": lambda: ["native"]})
    assert h.seen == ["kernelcraft:fused", "kernelcraft:unfused", "openmm_native"]
    assert dec["mode"] == "benchmark" and dec["measured_in"] == "openmm_context"
    assert dec["chosen"] == "openmm_native" and region is None
    assert dec["alternatives_source"]["openmm_native"] == "OpenMM 实测"


def test_decide_openmm_picks_kernelcraft_and_reports():
    h = _FakeHarness({"kernelcraft:fused": 35.0, "kernelcraft:unfused": 390.0, "openmm_native": 556.0})
    region, dec = region_bench.decide(None, _spec(32), _with_checks(0.05), force_benchmark=True, harness=h,
                                      alternative_forces={"openmm_native": lambda: ["native"]})
    assert dec["chosen"] == "kernelcraft:fused" and region is not None
    assert any("per step in OpenMM" in line for line in region["explain_lines"])
