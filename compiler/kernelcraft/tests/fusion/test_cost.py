"""V1-6 cost model 选择(无 GPU;常数固定为 181 2080 Ti 的一次标定值,只用于检验选择逻辑)。

- 负例(RFC V1 必须有):含一个 256×256 大 contact 的批里,"全部单 block 融合"预测慢一个数量级 → 不选;
  单独一个大 contact → 保持 unfused(保留 kernel 边界)。
- 不同 CV 组合 → 不同计划(K2 / K8 / skew / 单个大 contact)。
- 可复现(I5):同输入两次选择逐字节相同;beam 加宽不会变差;有 spill 的 lowering 不可选;no_fuse 照常生效。
"""
import copy
import json
import math

import pytest

from kernelcraft.analysis import cost, fusion
from kernelcraft.analysis.build import build_step_ir
from kernelcraft.verification import systems

CONSTS = {"n_sm": 68, "t_launch_us": 2.4568, "kernels": {
    "s": {"t0_us": 1.212, "c_us": 0.089466, "regs": 42, "local_bytes": 0, "blocks_per_sm": 4},
    "reduce": {"t0_us": 4.0863, "c_us": 0.00083773, "regs": 18, "local_bytes": 0, "blocks_per_sm": 4},
    "f": {"t0_us": 7.2037, "c_us": 0.081819, "regs": 52, "local_bytes": 0, "blocks_per_sm": 4},
    "block": {"t0_us": 3.8088, "c_us": 0.122, "regs": 58, "local_bytes": 0, "blocks_per_sm": 4},
    "dist": {"t0_us": 2.4906, "c_us": -0.00048516, "regs": 42, "local_bytes": 0, "blocks_per_sm": 4},
    "kick_drift": {"t0_us": 1.3684, "c_us": 0.0002367, "regs": 14, "local_bytes": 0, "blocks_per_sm": 4},
    "kick": {"t0_us": 0.9573, "c_us": 0.00014713, "regs": 14, "local_bytes": 0, "blocks_per_sm": 4}}}
MODEL = cost.Model(CONSTS)


def _contact(name, a, b):
    return {"name": name, "type": "cv_contact_bias", "kind": "force_provider",
            "params": {"group_a": {"indices": a}, "group_b": {"indices": b},
                       "r0": 0.5, "p": 6, "k": 1.0, "c0": 2.0},
            "inputs": [{"buffer": "positions", "epoch": "t"}],
            "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]}


def _spec(n_small, big=0, n_dist=0):
    """md64 骨架换成 N=1024 的大体系(只用于 lowering 尺寸,不运行):n_small 个 4×4 contact、可选一个 big×big。"""
    spec, *_ = systems.cv_md_system(n_dist, 0)
    spec["system"]["n_particles"] = 1024
    ops = [o for o in spec["operators"] if o["type"] != "rmsd_observer"]
    for c in range(n_small):
        ops.append(_contact(f"cs{c}", list(range(8 * c, 8 * c + 4)), list(range(8 * c + 4, 8 * c + 8))))
    if big:
        ops.append(_contact("cbig", list(range(big)), list(range(1024 - big, 1024))))
    spec["operators"] = ops
    spec["contract"]["operators_declared"] = [o["name"] for o in ops]
    return spec


def _select(spec, beam=4, constraints=None):
    ir = build_step_ir(spec)
    fp = fusion.propose(ir, constraints)
    return ir, fp, cost.select(ir, fp, MODEL, beam=beam, constraints=constraints)


def _summary(sel):
    return sorted((g["lowering"], len(g["members"])) for g in sel["accepted"])


def test_negative_big_contact_never_block():
    ir, fp, sel = _select(_spec(15, big=256))
    big = next(o["id"] for o in ir["operators"] if o["name"] == "cbig")
    for g in sel["accepted"]:
        if big in g["members"]:
            assert g["lowering"] != "kc_tpl_contact_block"
    block_all = copy.deepcopy(fp)
    for g in block_all["accepted"]:
        if g["lowering"] == "kc_tpl_contact_batch":
            g["lowering"] = "kc_tpl_contact_block"
    p_block = cost.predict_plan(MODEL, ir, block_all)
    p_sel, p_b1 = cost.predict_plan(MODEL, ir, sel), cost.predict_plan(MODEL, ir, None)
    assert p_block > 10 * p_b1            # 全部单 block 融合 比 不融合 慢一个数量级(负例)
    assert p_sel <= min(p_b1, cost.predict_plan(MODEL, ir, fp)) + 1e-9


def test_single_big_contact_stays_unfused():
    ir, _fp, sel = _select(_spec(0, big=256))
    assert not any(g["types"][0] == "cv_contact_bias" for g in sel["accepted"])
    d = next(x for x in sel["decisions"] if x["kind"] == "batch")
    sg = d["subgroups"][0]
    assert sg["chosen"] == "unfused"
    assert sg["options_us"]["kc_tpl_contact_block"] > 10 * sg["options_us"]["unfused"]


def test_different_compositions_different_plans():
    plans = {k: json.dumps(_summary(_select(s)[2])) for k, s in {
        "one_small": _spec(1), "eight_small": _spec(8, n_dist=4),
        "skew": _spec(15, big=256), "big_only": _spec(0, big=256)}.items()}
    assert len(set(plans.values())) == 4, plans


def test_small_contacts_use_block():
    _ir, _fp, sel = _select(_spec(8))
    assert ("kc_tpl_contact_block", 8) in _summary(sel)


def test_deterministic_bytes():
    a = json.dumps(_select(_spec(15, big=256))[2], sort_keys=True, ensure_ascii=False)
    b = json.dumps(_select(_spec(15, big=256))[2], sort_keys=True, ensure_ascii=False)
    assert a == b


def test_wider_beam_not_worse():
    t = {}
    for beam in (1, 4, 8):
        ir, _fp, sel = _select(_spec(15, big=256), beam=beam)
        t[beam] = cost.predict_plan(MODEL, ir, sel)
    assert t[8] <= t[4] + 1e-9 <= t[1] + 2e-9


def test_spill_makes_lowering_infeasible():
    consts = copy.deepcopy(CONSTS)
    consts["kernels"]["block"]["local_bytes"] = 64     # 假设单 block kernel 有 spill
    m = cost.Model(consts)
    assert math.isinf(m.contact_block([16]))
    ir = build_step_ir(_spec(8))
    sel = cost.select(ir, fusion.propose(ir), m)
    assert all(g["lowering"] != "kc_tpl_contact_block" for g in sel["accepted"])


def test_no_fuse_respected():
    spec = _spec(8)
    _ir, _fp, sel = _select(spec, constraints={"no_fuse": ["cs0", "cs1"]})
    names = {o["id"]: o["name"] for o in _ir["operators"]}
    for g in sel["accepted"]:
        assert not ({"cs0", "cs1"} & {names[m] for m in g["members"]})


def test_piecewise_interp_no_extrapolation_below():
    """分段线性:最小点以下取最小点的值(fulda 上两点直线外推出负值的修正);点间线性;最大点以上沿末段斜率。"""
    pts = [[64, 10.0], [256, 13.0], [1792, 119.0]]
    assert cost._interp(pts, 16) == 10.0
    assert cost._interp(pts, 160) == pytest.approx(11.5)
    assert cost._interp(pts, 1792 + 1536) == pytest.approx(119.0 + 106.0)
    m = cost.Model({"model": "piecewise_linear", "n_sm": 170, "t_launch_us": 1.35,
                    "kernels": {"f": {"points": pts, "local_bytes": 0, "blocks_per_sm": 5}}})
    assert m.kern("f", 1) == 10.0 > 1.35
