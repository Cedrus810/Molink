"""V1-4 CUDA Graph 执行器:graph on/off 身份变换 gate(docs/KERNELCRAFT_V1_PLAN_DRAFT.md §4 V1-4)。需要 GPU。

同一计划(B1 unfused 与 V1-3 融合计划各一份)、同一初态:graph replay vs 普通发射,逐项比较
- 每个记录点的全部 record 与逐算子能量分量 energy_partial_op<k>@t+1(02 §5.3);
- 末态坐标 / 速度;
两种 graph 路径都测:"instantiate"(每个槽对换相位各实例化一个 exec)与 "update"(单 exec +
cudaGraphExecUpdate)。另核对:
- 捕获到的每张 graph 的 kernel 节点数 = 计划每步应起的 kernel 数(捕获没有漏/多发射);
- 相位数 = 2(3 对不相交槽对换),update 次数 = 步数 − 1;
- trace:逐实例写次数仍与 IR 期望一致,同步次数 = 步数 + 1(D-4:graph 模式每步仍同步);
- graph replay 中设备守卫置位(RMSD 组索引越界)在该步同步点报 KC_ERR_INDEX、安全停止。
容差:tolerance/kernelcraft-v1/base.json 的 graph_vs_nograph_* 条目。
"""
import ctypes as C

import numpy as np
import pytest

from kernelcraft.analysis import fusion
from kernelcraft.analysis.build import build_step_ir
from kernelcraft.backends.cuda import binding_table as bt
from kernelcraft.runtime import executor, trace
from kernelcraft.verification import systems
from kernelcraft.verification.tolerance import DEFAULT, Policy

try:
    LIB = bt.load()
except Exception as _e:  # noqa: BLE001
    pytest.skip(f"GPU kernel 不可用:{_e}", allow_module_level=True)

POL = Policy(DEFAULT.parents[1] / "kernelcraft-v1" / "base.json")
NSTEPS, EVERY = 200, 10
CASES = {"md64": systems.md_system(), "md64+32cv": systems.cv_md_system(16, 16)}


def _setup(name, fused):
    spec, m, x, v, refs = CASES[name]
    ir = build_step_ir(spec)
    parts = [i["instance"] for i in next(o for o in ir["operators"]
                                         if o["type"] == "energy_reduce")["inputs"]]
    plan = executor.lower(ir, spec, m, x, v, refs=refs,
                          fusion_plan=fusion.propose(ir) if fused else None)
    return ir, plan, parts


@pytest.fixture(scope="module",
                params=[(c, f, g) for c in sorted(CASES) for f in (False, True)
                        for g in ("instantiate", "update")],
                ids=lambda p: f"{p[0]}-{'fused' if p[1] else 'b1'}-{p[2]}")
def pair(request):
    name, fused, gmode = request.param
    ir, plan, parts = _setup(name, fused)
    off = executor.run(LIB, plan, NSTEPS, record_every=EVERY, extra_records=parts)
    on = executor.run(LIB, plan, NSTEPS, record_every=EVERY, extra_records=parts, graph=gmode)
    return gmode, ir, plan, off, on


def test_records_and_intermediates_identical(pair):
    _g, _ir, _p, off, on = pair
    assert set(off["records"]) == set(on["records"])
    for k in off["records"]:
        a, b = on["records"][k], off["records"][k]
        rel = float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
        assert POL.judge("graph_vs_nograph_record", rel), (k, rel)


def test_final_state_identical(pair):
    _g, _ir, _p, off, on = pair
    for k in ("positions", "velocities"):
        rel = float(np.max(np.abs(on["final"][k] - off["final"][k])) /
                    np.max(np.abs(off["final"][k])))
        assert POL.judge("graph_vs_nograph_state", rel), (k, rel)


def test_graph_nodes_match_plan(pair):
    gmode, _ir, plan, _off, on = pair
    g = on["trace"]["graph"]
    assert g["mode"] == gmode and g["phases"] == 2
    exp = executor.kernels_per_step(plan)
    assert g["nodes_per_graph"] == [exp, exp]          # 每个相位的 graph 都恰好含整表 kernel
    assert g["updates"] == (NSTEPS - 1 if gmode == "update" else 0)
    assert g["capture_ms"] > 0 and g["instantiate_ms"] > 0


def test_trace_with_graph(pair):
    _g, ir, _p, off, on = pair
    assert trace.write_count_mismatches(ir, on, NSTEPS) == {}
    assert on["trace"]["sync_count"] == off["trace"]["sync_count"] == NSTEPS + 1
    assert on["trace"]["launch_counts"] == off["trace"]["launch_counts"]
    assert on["trace"]["timeline_ms"] is None           # graph 模式无逐 kernel timeline


@pytest.mark.parametrize("gmode", ["instantiate", "update"])
def test_device_guard_inside_graph(gmode):
    """RMSD 组索引越界只在 step 内(observer 不进 boot)触发:graph replay 后的同步点报错。"""
    _ir, plan, _parts = _setup("md64", False)
    gslot = plan.key_slot("static:rmsd.group")
    bad = plan.slot_host[gslot].copy()
    bad[3] = 10_000
    plan.slot_host[gslot] = bad
    with pytest.raises(bt.KCError) as ei:
        executor.run(LIB, plan, 5, graph=gmode)
    assert ei.value.code == bt.KC_ERR_INDEX
    # 安全停止后库仍可用(守卫标志已清零):同一计划改回合法索引能正常跑
    plan.slot_host[gslot] = np.asarray(list(range(16)), dtype=np.int32)
    executor.run(LIB, plan, 5, graph=gmode)
