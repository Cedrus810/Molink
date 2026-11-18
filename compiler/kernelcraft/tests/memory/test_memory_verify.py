"""V1-5 memory planner 的独立复核(R-02 arena 版)与负向注入。无需 GPU。

正向:md64 / md64+32cv × (B1, 融合) 的内存计划复核零诊断;forces、velocities 两对 @t/@t+1 合并,
positions 不合并(rmsd 在 positions@t+1 产生后仍读 positions@t);arena 小于逐槽分配之和。
负向(D-7):对合法计划改偏移,构造同时存活的两槽共址 / 对换对非法合并 / 未对齐 / 缺偏移,
复核必须报 KC-E002;执行器拿到非法计划时在分配显存之前拒绝(MemoryPlanError)。
"""
import copy

import pytest

from kernelcraft.analysis import fusion
from kernelcraft.analysis.build import build_step_ir
from kernelcraft.lowering import memory as M
from kernelcraft.runtime import executor
from kernelcraft.verification import systems

CASES = {"md64": systems.md_system(), "md64+32cv": systems.cv_md_system(16, 16)}


def _plan(name, fused):
    spec, m, x, v, refs = CASES[name]
    ir = build_step_ir(spec)
    plan = executor.lower(ir, spec, m, x, v, refs=refs,
                          fusion_plan=fusion.propose(ir) if fused else None)
    hr = [s for _, s in plan.records]
    return plan, hr, M.plan_memory(plan, hr)


@pytest.fixture(params=[(c, f) for c in sorted(CASES) for f in (False, True)],
                ids=lambda p: f"{p[0]}-{'fused' if p[1] else 'b1'}")
def case(request):
    return _plan(*request.param)


def test_plan_verifies_and_shrinks(case):
    plan, hr, mp = case
    assert M.verify(plan, mp, hr) == []
    assert mp["merged"] == [["forces@t", "forces@t+1"], ["velocities@t", "velocities@t+1"]]
    off = mp["offsets"]
    assert off[plan.key_slot("positions@t")] != off[plan.key_slot("positions@t+1")]
    assert mp["arena_bytes"] < mp["unplanned_bytes"]


def _live_pair(plan, mp):
    """找两个在 step 阶段同时存活、当前不共址的父槽(用于注入)。"""
    a, b = plan.key_slot("forces@t+1"), plan.key_slot("positions@t+1")
    return a, b


def test_overlap_of_live_slots_rejected(case):
    plan, hr, mp = case
    bad = copy.deepcopy(mp)
    a, b = _live_pair(plan, mp)
    bad["offsets"][b] = bad["offsets"][a]          # forces@t+1 与 positions@t+1 在力块里同时存活
    assert "KC-E002" in {x.code for x in M.verify(plan, bad, hr)}


def test_scratch_over_live_state_rejected(case):
    plan, hr, mp = case
    bad = copy.deepcopy(mp)
    lj = plan.key_slot("scratch:lj")
    bad["offsets"][lj] = bad["offsets"][plan.key_slot("forces@t+1")]   # LJ 发射时 forces@t+1 正在累加
    assert "KC-E002" in {x.code for x in M.verify(plan, bad, hr)}


def test_illegal_swap_merge_rejected(case):
    plan, hr, mp = case
    bad = copy.deepcopy(mp)
    bad["offsets"][plan.key_slot("positions@t+1")] = bad["offsets"][plan.key_slot("positions@t")]
    assert "KC-E002" in {x.code for x in M.verify(plan, bad, hr)}


def test_host_read_record_must_survive_to_step_end(case):
    """record 在 step 末被拷回:让后面的 scratch 覆盖它 → 拒(对照:不把它当 host 读时,这个共址是合法的)。"""
    plan, hr, mp = case
    rec = plan.key_slot(next(i for i, _ in plan.records if i.startswith("energy_total")))
    ke = plan.key_slot("scratch:kinetic_energy")   # kinetic_energy 在 energy_reduce 之后发射
    bad = copy.deepcopy(mp)
    bad["offsets"][ke] = bad["offsets"][rec]
    assert "KC-E002" in {x.code for x in M.verify(plan, bad, hr)}


def test_misaligned_and_missing_rejected(case):
    plan, hr, mp = case
    bad = copy.deepcopy(mp)
    p = plan.key_slot("positions@t")
    bad["offsets"][p] += 8
    assert "KC-E002" in {x.code for x in M.verify(plan, bad, hr)}
    bad = copy.deepcopy(mp)
    del bad["offsets"][p]
    assert "KC-E002" in {x.code for x in M.verify(plan, bad, hr)}


def test_executor_refuses_bad_plan_before_allocating(case):
    plan, hr, mp = case
    bad = copy.deepcopy(mp)
    a, b = _live_pair(plan, mp)
    bad["offsets"][b] = bad["offsets"][a]
    with pytest.raises(executor.MemoryPlanError) as ei:
        executor.run(None, plan, 10, mplan_override=bad)   # lib=None:证明在任何 CUDA 调用之前就拒绝
    assert all(x.code == "KC-E002" for x in ei.value.diagnostics)
