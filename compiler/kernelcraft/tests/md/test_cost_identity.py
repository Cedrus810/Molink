"""V1-6:单 block 融合模板与 cost model 选出的计划 vs B1 的身份变换 gate;标定可用性。需要 GPU。

- md64+32cv:contact 批强制用单 block 模板(kc_tpl_contact_block)/ cost model 选择的计划,vs B1 unfused,
  record + 逐算子能量分量、末态、trace 写次数(容差 fused_vs_unfused_*,同一物理量:融合计划 vs B1)。
- 单 block kernel 内的设备守卫:组索引越界 → KC_ERR_INDEX、安全停止。
- calibrate():常数有限、所有 kernel 无 local spill、检验点存在。
"""
import copy
import math

import numpy as np
import pytest

from kernelcraft.analysis import cost, fusion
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
SPEC, M, X, V, REFS = systems.cv_md_system(16, 16)
IR = build_step_ir(SPEC)
PARTS = [i["instance"] for i in next(o for o in IR["operators"]
                                     if o["type"] == "energy_reduce")["inputs"]]


@pytest.fixture(scope="module")
def consts():
    return cost.calibrate(LIB, reps=50, budget_us=10000.0)


def _block_plan():
    fp = copy.deepcopy(fusion.propose(IR))
    for g in fp["accepted"]:
        if g["lowering"] == "kc_tpl_contact_batch":
            g["lowering"] = "kc_tpl_contact_block"
    return fp


@pytest.fixture(scope="module")
def b1():
    return executor.run(LIB, executor.lower(IR, SPEC, M, X, V, refs=REFS), NSTEPS,
                        record_every=EVERY, extra_records=PARTS)


@pytest.mark.parametrize("which", ["block", "cost"])
def test_identity_vs_b1(which, b1, consts):
    fp = _block_plan() if which == "block" else cost.select(IR, fusion.propose(IR), cost.Model(consts))
    if which == "cost":
        assert any(g["lowering"].startswith("kc_tpl_contact") for g in fp["accepted"])
    r = executor.run(LIB, executor.lower(IR, SPEC, M, X, V, refs=REFS, fusion_plan=fp), NSTEPS,
                     record_every=EVERY, extra_records=PARTS)
    for k in b1["records"]:
        a, b = r["records"][k], b1["records"][k]
        rel = float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
        assert POL.judge("fused_vs_unfused_record", rel), (k, rel)
    for k in ("positions", "velocities"):
        rel = float(np.max(np.abs(r["final"][k] - b1["final"][k])) / np.max(np.abs(b1["final"][k])))
        assert POL.judge("fused_vs_unfused_state", rel), (k, rel)
    assert trace.write_count_mismatches(IR, r, NSTEPS) == {}


def test_block_kernel_device_guard():
    fp = _block_plan()
    plan = executor.lower(IR, SPEC, M, X, V, refs=REFS, fusion_plan=fp)
    gid = next(g["id"] for g in fp["accepted"] if g["lowering"] == "kc_tpl_contact_block")
    s = plan.key_slot(f"static:{gid}.gidx")
    bad = plan.slot_host[s].copy()
    bad[0] = 100_000
    plan.slot_host[s] = bad
    with pytest.raises(bt.KCError) as ei:
        executor.run(LIB, plan, 3)
    assert ei.value.code == bt.KC_ERR_INDEX


def test_calibration_sane(consts):
    assert consts["n_sm"] > 0 and consts["t_launch_us"] > 0
    assert consts["model"] == "piecewise_linear"
    for name, r in consts["kernels"].items():
        ws = [w for w, _t in r["points"]]
        assert ws == sorted(set(ws)) and all(math.isfinite(t) and t > 0 for _w, t in r["points"]), name
        # cvg / cvb(ABI 16):单 block CV kernel 本身带栈帧(局部数组、exp / log / sincos),分组与不分组两个选项都是这类
        # kernel,cost model 对它们不按 spill 判不可行(analysis/cost.py Model.cv_*),这里只查驻留数
        assert (r["local_bytes"] == 0 or name in ("cvg", "cvb")) and r["blocks_per_sm"] > 0, name
        assert all(x["measured_us"] > 0 for x in r["check"]), name
