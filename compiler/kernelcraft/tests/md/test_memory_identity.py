"""V1-5 memory planner:arena 计划 vs 逐槽分配的身份变换 gate(docs/KERNELCRAFT_V1_PLAN_DRAFT.md §4 V1-5)。需要 GPU。

同一计划(B1 / V1-3 融合)、同一初态,memory_plan=True vs False,普通发射与 CUDA Graph 两种执行:
- record + 逐算子能量分量(额外拷回的 energy partial 也是 host 读,planner 必须让它活到 step 末);
- 末态坐标 / 速度;trace 写次数、同步次数不变;
- 分配:arena 一次分配,字节数 < 逐槽之和;forces / velocities 两对合并。
复用若越权(读到被别的 buffer 覆盖的值),record 或末态会出现 O(1) 偏差——这是对 liveness 的端到端检查。
容差:tolerance/kernelcraft-v1/base.json 的 planned_vs_unplanned_* 条目。
"""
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


@pytest.fixture(scope="module",
                params=[(c, f, g) for c in sorted(CASES) for f in (False, True)
                        for g in (None, "instantiate")],
                ids=lambda p: f"{p[0]}-{'fused' if p[1] else 'b1'}-{p[2] or 'launch'}")
def pair(request):
    name, fused, graph = request.param
    spec, m, x, v, refs = CASES[name]
    ir = build_step_ir(spec)
    parts = [i["instance"] for i in next(o for o in ir["operators"]
                                         if o["type"] == "energy_reduce")["inputs"]]
    plan = executor.lower(ir, spec, m, x, v, refs=refs,
                          fusion_plan=fusion.propose(ir) if fused else None)
    off = executor.run(LIB, plan, NSTEPS, record_every=EVERY, extra_records=parts, graph=graph)
    on = executor.run(LIB, plan, NSTEPS, record_every=EVERY, extra_records=parts, graph=graph,
                      memory_plan=True)
    return ir, off, on


def test_records_and_intermediates_identical(pair):
    _ir, off, on = pair
    assert set(off["records"]) == set(on["records"])
    for k in off["records"]:
        a, b = on["records"][k], off["records"][k]
        rel = float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
        assert POL.judge("planned_vs_unplanned_record", rel), (k, rel)


def test_final_state_identical(pair):
    _ir, off, on = pair
    for k in ("positions", "velocities"):
        rel = float(np.max(np.abs(on["final"][k] - off["final"][k])) /
                    np.max(np.abs(off["final"][k])))
        assert POL.judge("planned_vs_unplanned_state", rel), (k, rel)


def test_trace_and_allocation(pair):
    ir, off, on = pair
    assert trace.write_count_mismatches(ir, on, NSTEPS) == {}
    assert on["trace"]["sync_count"] == off["trace"]["sync_count"] == NSTEPS + 1
    mo, mf = on["trace"]["memory"], off["trace"]["memory"]
    assert mo["planned"] and not mf["planned"]
    assert mo["allocations"] == 1 < mf["allocations"]
    assert mo["allocated_bytes"] < mf["allocated_bytes"]
    assert mo["merged"] == [["forces@t", "forces@t+1"], ["velocities@t", "velocities@t+1"]]
