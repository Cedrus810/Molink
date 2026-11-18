"""V1-2:融合候选生成 + 合法性(无 GPU)。D-7:FL-1…FL-4 每条都有负向测试。"""
import json

import pytest

from kernelcraft.analysis import fusion
from kernelcraft.analysis.build import build_step_ir
from kernelcraft.verification import systems


def _spec(n_dist=4, n_cont=4, rmsd=True):
    """md64 体系 + distance / contact 交替(topo 序中两类成员不连续)+ 可选 rmsd。"""
    spec, *_ = systems.md_system()
    base = [o for o in spec["operators"] if o["type"] in ("harmonic_bond", "lj_cutoff")]
    extra = []
    for c in range(max(n_dist, n_cont)):
        if c < n_dist:
            extra.append({"name": f"cvd{c}", "type": "cv_distance_bias", "kind": "force_provider",
                          "params": {"i": c, "j": 32 + c, "k": 5.0, "d0": 0.8},
                          "inputs": [{"buffer": "positions", "epoch": "t"}],
                          "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]})
        if c < n_cont:
            extra.append({"name": f"cvc{c}", "type": "cv_contact_bias", "kind": "force_provider",
                          "params": {"group_a": {"indices": [c, c + 1]},
                                     "group_b": {"indices": [40 + c, 41 + c]},
                                     "r0": 0.5, "p": 6, "k": 1.0, "c0": 1.0},
                          "inputs": [{"buffer": "positions", "epoch": "t"}],
                          "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]})
    tail = [o for o in spec["operators"] if o["type"] == "rmsd_observer"] if rmsd else []
    spec["operators"] = base + extra + tail
    spec["contract"]["operators_declared"] = [o["name"] for o in spec["operators"]]
    return spec


IR = build_step_ir(_spec())


def _by(ir, *types):
    return [o["id"] for o in ir["operators"] if o["type"] in types]


def _ids(ir, name):
    return next(o["id"] for o in ir["operators"] if o["name"] == name)


def test_propose_finds_batches_and_chain():
    plan = fusion.propose(IR)
    acc = {(g["kind"], tuple(g["types"])): g for g in plan["accepted"]}
    assert ("batch", ("cv_distance_bias",) * 4) in acc
    assert ("batch", ("cv_contact_bias",) * 4) in acc
    assert ("chain", ("vv_v_half", "vv_x")) in acc
    assert acc[("chain", ("vv_v_half", "vv_x"))]["lowering"] == "kc_tpl_kick_drift"
    assert acc[("batch", ("cv_distance_bias",) * 4)]["lowering"] == "kc_tpl_distance_batch"
    assert plan["rejected"] == [] and plan["not_lowerable"] == []
    # 全局归约算子与 LJ/键不在任何组里
    grouped = {m for g in plan["accepted"] for m in g["members"]}
    for t in ("rmsd_observer", "energy_reduce", "kinetic_energy", "force_zero", "lj_cutoff"):
        assert not grouped & set(_by(IR, t)), t


def test_propose_deterministic():
    a = json.dumps(fusion.propose(IR), sort_keys=True)
    b = json.dumps(fusion.propose(build_step_ir(_spec())), sort_keys=True)
    assert a == b


# ---------------------------------------------------------------- 负向(D-7)

def test_fl1_chain_across_physical_edge():
    """force_zero → 力算子 是 PHYSICAL 清零次序;作 chain 合并即拒(也触 FL-2)。"""
    g = [_ids(IR, "force_zero"), _ids(IR, "cvd0")]
    codes = {x.code for x in fusion.check_group(IR, "chain", g)}
    assert "KC-F001" in codes


def test_fl1_batch_members_dependent():
    """vv_v_half → vv_x 有 RAW 边,不能作 batch(水平合并要求相互独立)。"""
    g = [_ids(IR, "vv_v_half"), _ids(IR, "vv_x")]
    diags = fusion.check_group(IR, "batch", g)
    assert any(x.code == "KC-F001" and x.ref == "FL-1" for x in diags)


def test_fl2_global_reduction_boundary():
    """RFC §2.1:RMSD 全局归约与逐粒子算子不能合成 chain;contact 需全局 C,也不能进 chain。"""
    rm = [_ids(IR, "vv_v_half2"), _ids(IR, "rmsd")]
    assert "KC-F002" in {x.code for x in fusion.check_group(IR, "chain", rm)}
    cc = [_ids(IR, "cvc0"), _ids(IR, "vv_v_half2")]
    assert "KC-F002" in {x.code for x in fusion.check_group(IR, "chain", cc)}
    mixed = [_ids(IR, "cvd0"), _ids(IR, "cvc0")]   # batch 混 type
    assert "KC-F002" in {x.code for x in fusion.check_group(IR, "batch", mixed)}


def test_fl3_contraction_creates_cycle():
    """vv_v_half 与 vv_v_half2 之间夹着 vv_x 与整个力块:收缩成环。"""
    g = [_ids(IR, "vv_v_half"), _ids(IR, "vv_v_half2")]
    diags = fusion.check_group(IR, "chain", g)
    assert any(x.code == "KC-F003" for x in diags)


def test_fl4_user_constraints():
    d4 = sorted(_by(IR, "cv_distance_bias"))
    nf = fusion.check_group(IR, "batch", d4, {"no_fuse": ["cvd2"]})
    assert any(x.code == "KC-F004" and "no_fuse" in x.message for x in nf)
    nr = fusion.check_group(IR, "batch", d4, {"no_reorder": True})   # 与 contact 交替 → 不连续
    assert any(x.code == "KC-F004" and "no_reorder" in x.message for x in nr)
    dt = fusion.check_group(IR, "batch", d4, {"deterministic": True})
    assert any(x.code == "KC-F004" and "deterministic" in x.message for x in dt)
    # 约束下 propose 把这些组放进 rejected,chain(无 atomic、无约束冲突)仍被接受
    plan = fusion.propose(IR, {"deterministic": True})
    assert {tuple(g["types"]) for g in plan["accepted"]} == {("vv_v_half", "vv_x")}
    assert len(plan["rejected"]) == 2


def test_d7_every_rule_has_negative_test():
    hit = set()
    hit |= {x.ref for x in fusion.check_group(IR, "chain", [_ids(IR, "force_zero"), _ids(IR, "cvd0")])}
    hit |= {x.ref for x in fusion.check_group(IR, "chain", [_ids(IR, "vv_v_half2"), _ids(IR, "rmsd")])}
    hit |= {x.ref for x in fusion.check_group(IR, "chain", [_ids(IR, "vv_v_half"), _ids(IR, "vv_v_half2")])}
    hit |= {x.ref for x in fusion.check_group(IR, "batch", sorted(_by(IR, "cv_distance_bias")),
                                              {"no_fuse": ["cvd0"]})}
    assert hit >= {"FL-1", "FL-2", "FL-3", "FL-4"}


def test_single_member_types_not_proposed():
    ir = build_step_ir(_spec(n_dist=1, n_cont=0, rmsd=False))
    plan = fusion.propose(ir)
    assert [tuple(g["types"]) for g in plan["accepted"]] == [("vv_v_half", "vv_x")]


@pytest.mark.parametrize("k", [0, 2, 8, 32])
def test_cv_sweep_workloads(k):
    """V1-0 的 K 系列:k 个 CV 全部进 batch(distance 与 contact 各一组)。"""
    ir = build_step_ir(_spec(n_dist=k // 2 + k % 2, n_cont=k // 2, rmsd=False))
    plan = fusion.propose(ir)
    n_in_batch = sum(len(g["members"]) for g in plan["accepted"] if g["kind"] == "batch")
    nd, nc = k // 2 + k % 2, k // 2
    assert n_in_batch == (nd if nd > 1 else 0) + (nc if nc > 1 else 0)
