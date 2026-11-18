"""批次 2 正向:合法 IR 零误报(02 §4;03 批次 2 验收)。

覆盖:示例 c0/c1、rmsd 观测 spec、cv_contact spec;verify() 直接调用与
build_step_ir 全管线(内部也跑 verifier)两条路。
"""
from pathlib import Path

import pytest

from kernelcraft.analysis.build import build_step_ir
from kernelcraft.analysis.verifier import rules
from kernelcraft.frontends import step_spec
from specutil import add_op, base_spec

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "step_specs"


def _spec_c0_c1(name):
    spec, diags = step_spec.load_spec_file(EXAMPLES / name, check_files=False)
    assert diags == [], [x.to_dict() for x in diags]
    return spec


def _spec_rmsd():
    s = base_spec()
    add_op(s, {
        "name": "rmsd", "type": "rmsd_observer", "kind": "observer",
        "params": {"group": {"indices": [0, 1, 2, 3]}, "ref_file": "ref.npy"},
        "inputs": [{"buffer": "positions", "epoch": "t"}],
        "outputs": [],
    })
    return s


def _spec_contact():
    s = base_spec()
    add_op(s, {
        "name": "cv_c", "type": "cv_contact_bias", "kind": "force_provider",
        "params": {"group_a": {"indices": [0, 1, 2, 3]},
                   "group_b": {"indices": [4, 5, 6, 7]},
                   "r0": 0.5, "p": 6, "k": 10.0, "c0": 1.0},
        "inputs": [{"buffer": "positions", "epoch": "t"}],
        "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}],
    })
    return s


SPECS = {
    "c0": _spec_c0_c1("c0.json"),
    "c1": _spec_c0_c1("c1.json"),
    "rmsd": _spec_rmsd(),
    "contact": _spec_contact(),
}


@pytest.mark.parametrize("kind", sorted(SPECS))
def test_verify_zero_false_alarm(kind):
    ir = build_step_ir(SPECS[kind])  # 内部跑 verifier,拒绝即 raise
    assert ir["diagnostics"] == []
    assert rules.verify(ir) == []  # 直接调用同样零诊断


def test_verify_deterministic():
    ir = build_step_ir(SPECS["c1"])
    a = rules.verify(ir)
    b = rules.verify(ir)
    assert a == b == sorted(a)


def test_all_rule_ids_reported():
    """02 §4.1:拒绝时诊断必须含规则号(ref 字段)。"""
    from defect_injection import INJECTIONS
    for iid, base, _expected, fn in INJECTIONS:
        ir = fn(build_step_ir(SPECS[base]))
        diags = rules.verify(ir)
        assert diags, f"{iid}: 注入未被捕获"
        assert all(x.ref.startswith("R-") for x in diags), iid


@pytest.mark.parametrize("kind", ["c0", "rmsd", "contact"])
@pytest.mark.parametrize("name", ["forces", "velocities"])
def test_r02_liveness_allows_disjoint_epochs(kind, name):
    """V1-5 liveness 版 R-02 防误报:forces@t 在 vv_v_half 用完后 forces@t+1 才清零;velocities@t 在
    vv_v_half 用完后 velocities@t+1 才由 vv_v_half2 写出——两个 epoch 区间不相交,共用存储合法。"""
    ir = build_step_ir(SPECS[kind])
    next(b for b in ir["buffers"] if b["name"] == name)["alias_policy"] = "epochs_share_storage"
    assert [x for x in rules.verify(ir) if x.code == "KC-E002"] == []


@pytest.mark.parametrize("kind", ["c0", "rmsd"])
def test_r02_liveness_rejects_positions(kind):
    """positions@t 与 positions@t+1 在 vv_x 同节点读旧写新(c0),rmsd 还在之后读旧版:都必须拒。"""
    ir = build_step_ir(SPECS[kind])
    next(b for b in ir["buffers"] if b["name"] == "positions")["alias_policy"] = \
        "epochs_share_storage"
    assert {x.code for x in rules.verify(ir)} == {"KC-E002"}
