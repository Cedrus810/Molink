"""力区域计划(M-D 第一段第 1 步;docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md §4)。需要 GPU。

同一 spec、同一坐标:
- 力区域计划(runtime/force_region.export + kc_exec_forces,ABI 11)的力 vs 原执行器 boot 力块
  (executor.run(nsteps=0) 的 forces@t)——同一组 kernel、同一发射序(unfused 与 fused 各比各)。
  不能要求逐位:力用 double atomicAdd 累加,同一份计划连跑两次就差 1e-16 量级的相对值(2026-11-20 fulda 实测
  3.6e-15 / 5.7e-14,力 ~2e2)。判据用已标定的 tolerance/kernelcraft-v1/base.json template_vs_unfused_force
  (max_component 相对 1e-10,依据见该文件:实测最坏残差的 ~1e4 倍);
- 能量:unfused 的 energy_total vs 逐算子 cross_check.gpu_evaluate 的能量按算子表序相加(同 kernel,判据相对 1e-12);
  fused vs unfused(融合模板与单算子 kernel 的求和顺序不同,判据相对 1e-12,V1-3 实测量级 1e-16);
- 计划经 json 往返后结果不变;explain 里融合组与 kernel 数合理。
"""
import copy
import json

import numpy as np
import pytest

from kernelcraft.analysis import fusion
from kernelcraft.analysis.build import build_step_ir
from kernelcraft.backends.cuda import binding_table as bt
from kernelcraft.runtime import executor, force_region
from kernelcraft.verification import cross_check, systems
from kernelcraft.verification.tolerance import DEFAULT, Policy

try:
    LIB = bt.load()
except Exception as _e:  # noqa: BLE001
    pytest.skip(f"GPU kernel 不可用:{_e}", allow_module_level=True)

CASES = {"md64": systems.md_system(), "md64+8cv": systems.cv_md_system(4, 4),
         "md64+32cv": systems.cv_md_system(16, 16)}
POL = Policy(DEFAULT.parents[1] / "kernelcraft-v1" / "base.json")
TAU_F = POL.items["template_vs_unfused_force"]["tau"]


def _rel_f(a, b):
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def _box(spec):
    return np.asarray(spec["system"]["box"], dtype=np.float64) if spec["system"]["pbc"] else None


def _boot_forces(spec, m, x, v, refs, fuse):
    ir = build_step_ir(spec)
    fp = fusion.propose(ir) if fuse else None
    res = executor.run(LIB, executor.lower(ir, spec, m, x, v, refs=refs, fusion_plan=fp), 0)
    return res["final"]["forces"]


def _sum_op_energies(spec, x):
    bonds = np.asarray(spec["system"]["topology"]["bonds"], dtype=np.int32).reshape(-1, 2)
    e = 0.0
    for op in spec["operators"]:
        if op["type"] == "rmsd_observer":
            continue
        r = cross_check.gpu_evaluate(LIB, op["type"], op["params"], x, box=_box(spec), bonds=bonds)
        e += r["energy"]
    return e


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("fuse", [False, True])
def test_forces_bitwise_vs_boot(case, fuse):
    spec, m, x, v, refs = CASES[case]
    region = force_region.export(copy.deepcopy(spec), refs=refs, fuse=fuse)
    f, _e = force_region.run(LIB, region, x, _box(spec))
    ref = _boot_forces(copy.deepcopy(spec), m, x, v, refs, fuse)
    assert _rel_f(f, ref) <= TAU_F, f"rel {_rel_f(f, ref):.3g} > {TAU_F}"


@pytest.mark.parametrize("case", sorted(CASES))
def test_energy(case):
    spec, m, x, v, refs = CASES[case]
    ru = force_region.export(copy.deepcopy(spec), refs=refs, fuse=False)
    rf = force_region.export(copy.deepcopy(spec), refs=refs, fuse=True)
    _f, eu = force_region.run(LIB, ru, x, _box(spec))
    _f, ef = force_region.run(LIB, rf, x, _box(spec))
    e_ops = _sum_op_energies(spec, x)
    assert abs(eu - e_ops) <= 1e-12 * max(abs(e_ops), 1.0), (eu, e_ops)
    assert abs(ef - eu) <= 1e-12 * max(abs(eu), 1.0), (ef, eu)


@pytest.mark.parametrize("case", sorted(CASES))
def test_json_roundtrip_and_explain(case):
    spec, m, x, v, refs = CASES[case]
    region = force_region.export(copy.deepcopy(spec), refs=refs, fuse=True)
    back = json.loads(json.dumps(region))
    f1, e1 = force_region.run(LIB, region, x, _box(spec))
    f2, e2 = force_region.run(LIB, back, x, _box(spec))
    assert _rel_f(f1, f2) <= TAU_F and abs(e1 - e2) <= 1e-12 * max(abs(e2), 1.0)
    ex = region["explain"]
    unfused = force_region.export(copy.deepcopy(spec), refs=refs, fuse=False)["explain"]
    assert ex["launches"] == len(region["launches"])
    assert "rmsd_observer" not in {d["op_name"] for d in region["launches"]}
    from collections import Counter
    n_by_type = Counter(o["type"] for o in spec["operators"] if o["type"].startswith("cv_"))
    if any(c >= 2 for c in n_by_type.values()):  # batch 融合要同 type 至少 2 个(analysis/fusion.py)
        assert ex["kernels_per_region"] < unfused["kernels_per_region"]
    else:
        assert ex["kernels_per_region"] == unfused["kernels_per_region"]


def test_rejects_bad_slot():
    spec, m, x, v, refs = CASES["md64"]
    region = force_region.export(copy.deepcopy(spec), refs=refs, fuse=False)
    bad = json.loads(json.dumps(region))
    bad["launches"][0]["slots"][0] = len(bad["slots"]) + 5
    with pytest.raises(bt.KCError, match="越界"):
        force_region.run(LIB, bad, x, _box(spec))
