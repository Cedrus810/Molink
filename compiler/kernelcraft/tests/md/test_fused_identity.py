"""V1-3 身份变换 gate(02 §5.3;docs/KERNELCRAFT_V1_PLAN_DRAFT.md §4 V1-3)。需要 GPU。

同一 spec、同一初态:融合计划(V1-2 accepted 组 → V1-1 模板)vs B1 unfused,逐项比较
- 每个记录点的全部 record(energy_total、kinetic_energy、各 CV 的 cv_value、rmsd)
  与**逐算子能量分量** energy_partial_op<k>@t+1(中间量,02 §5.3"不做总量对得上就算");
- 末态坐标 / 速度;
- trace:融合发射逐实例写次数仍与 IR 期望一致,同步次数不变。
容差:tolerance/kernelcraft-v1/base.json 的 fused_vs_unfused_* 条目(依据见该文件)。
"""
import copy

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


CASES = {"md64": systems.md_system(), "md64+8cv": systems.cv_md_system(4, 4),
         "md64+32cv": systems.cv_md_system(16, 16)}


@pytest.fixture(scope="module", params=sorted(CASES))
def pair(request):
    spec, m, x, v, refs = CASES[request.param]
    ir = build_step_ir(spec)
    fp = fusion.propose(ir)
    parts = [i["instance"] for i in next(o for o in ir["operators"]
                                         if o["type"] == "energy_reduce")["inputs"]]
    u = executor.run(LIB, executor.lower(ir, spec, m, x, v, refs=refs), NSTEPS,
                     record_every=EVERY, extra_records=parts)
    fplan = executor.lower(ir, spec, m, x, v, refs=refs, fusion_plan=fp)
    f = executor.run(LIB, fplan, NSTEPS, record_every=EVERY, extra_records=parts, trace_steps=1)
    return request.param, ir, fp, fplan, u, f


def test_fusion_actually_applied(pair):
    name, _ir, fp, fplan, _u, _f = pair
    kinds = sorted((g["kind"], g["types"][0]) for g in fp["accepted"])
    assert ("chain", "vv_v_half") in kinds                      # VV 链总在
    if name != "md64":
        assert ("batch", "cv_distance_bias") in kinds and ("batch", "cv_contact_bias") in kinds
    assert len(fplan.step) < len(_ir["operators"])              # 发射条数确实减少


def test_records_and_intermediates_identical(pair):
    _n, _ir, _fp, _p, u, f = pair
    assert set(u["records"]) == set(f["records"])
    for k in u["records"]:
        a, b = f["records"][k], u["records"][k]
        rel = float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
        assert POL.judge("fused_vs_unfused_record", rel), (k, rel)


def test_final_state_identical(pair):
    _n, _ir, _fp, _p, u, f = pair
    for k in ("positions", "velocities"):
        rel = float(np.max(np.abs(f["final"][k] - u["final"][k])) / np.max(np.abs(u["final"][k])))
        assert POL.judge("fused_vs_unfused_state", rel), (k, rel)


def test_trace_with_fusion(pair):
    _n, ir, _fp, fplan, u, f = pair
    assert trace.write_count_mismatches(ir, f, NSTEPS) == {}      # 融合后逐实例写次数仍对得上 IR
    assert f["trace"]["sync_count"] == u["trace"]["sync_count"] == NSTEPS + 1
    assert set(f["trace"]["launch_counts"].values()) == {NSTEPS}
    assert any(lbl in fplan.fused for lbl in f["trace"]["step_ops"])
