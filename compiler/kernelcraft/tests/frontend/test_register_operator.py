"""算子描述符统一入口(M-D 第二段 D1,docs/PLAN_2026-11-22_MD2_FOUNDATION.md):
- 派生集合与 D1 之前写死的常数相同;
- register_operator 的字段检查(缺字段、重名、未知效应 / domain、batch 缺 cost、bindable 不合法、缺 oracle);
- 登记后立即进入 fusion / executor 的派生集合,撤销后消失;oracle.evaluate 回退到登记的 oracle。
无 GPU。"""
import numpy as np
import pytest

from kernelcraft.analysis import fusion
from kernelcraft.api import operators_registry as reg
from kernelcraft.operators import oracle
from kernelcraft.runtime import executor

# D1 之前 analysis/fusion.py 与 runtime/executor.py 里写死的集合(src_before 快照),
# 加上 2026-11-23 新增的内建算子 cv_torsion_bias(可 batch、产力、不是全局边界)、2026-12-15 新增的
# cv_torsion_table_bias、cv_table_bias(产力;不 batch、不是全局边界)、cv_rmsd_bias / cv_bias(产力;全局边界)
BEFORE = {
    "FUSIBLE_BATCH_TYPES": {"cv_distance_bias", "cv_contact_bias", "cv_torsion_bias"},
    "ELEMENTWISE_TYPES": {"vv_v_half", "vv_x", "vv_v_half2"},
    "GLOBAL_BOUNDARY_TYPES": {"rmsd_observer", "energy_reduce", "kinetic_energy", "force_zero", "cv_contact_bias",
                              "cv_rmsd_bias", "cv_bias"},
    "FORCE_BLOCK_TYPES": {"force_zero", "harmonic_bond", "lj_cutoff", "cv_distance_bias", "cv_contact_bias",
                          "cv_torsion_bias", "cv_torsion_table_bias", "cv_table_bias", "cv_rmsd_bias", "cv_bias"},
}


def _oracle(params, x, box=None, bonds=(), base_dir=None):
    return {"energy": 0.0, "forces": np.zeros_like(x), "records": {}}


def _desc(**over):
    d = dict(kind=reg.KIND_FORCE, domain="PerPair",
             params={"i": ("int", lambda v: v >= 0), "j": ("int", lambda v: v >= 0),
                     "k": ("float", lambda v: v > 0)},
             inputs=(("positions", "t"),), outputs=(("forces", "t", "atomic_add"),),
             effects=("Read", "AtomicAdd", "Reduce"), accumulation="atomic", records=(), cutoff_box=False,
             oracle=_oracle)
    d.update(over)
    return d


@pytest.fixture
def scratch_type():
    name = "test_scratch_op"
    yield name
    if name in reg.OPERATORS:
        reg.unregister_operator(name)


def test_derived_sets_unchanged():
    assert set(fusion.FUSIBLE_BATCH_TYPES) == BEFORE["FUSIBLE_BATCH_TYPES"]
    assert set(fusion.ELEMENTWISE_TYPES) == BEFORE["ELEMENTWISE_TYPES"]
    assert set(fusion.GLOBAL_BOUNDARY_TYPES) == BEFORE["GLOBAL_BOUNDARY_TYPES"]
    assert set(executor.FORCE_BLOCK_TYPES) == BEFORE["FORCE_BLOCK_TYPES"]


def test_every_entry_has_d1_fields():
    for t, e in reg.OPERATORS.items():
        assert set(e["fusion"]) == {"batch", "elementwise", "global_boundary"}, t
        assert isinstance(e["bindable"], tuple), t
        assert e["cost"] is None or {"family", "size"} <= set(e["cost"]), t
        assert e["shared_terms"] in (None, "builtin") or callable(e["shared_terms"]), t
        if e["fusion"]["batch"]:
            assert e["cost"] is not None, t


@pytest.mark.parametrize("over, msg", [
    ({"effects": ("Read", "Teleport")}, "Teleport"),
    ({"effects": ("Opaque", "Read")}, "不能和其他效应"),
    ({"domain": "Galaxy"}, "domain"),
    ({"kind": reg.KIND_INTEGRATE}, "kind"),
    ({"fusion": {"batch": True}}, "cost"),
    ({"fusion": {"fuse_everything": True}}, "fusion 只认"),
    ({"bindable": ("i",)}, "float 参数"),
    ({"bindable": ("nope",)}, "float 参数"),
    ({"oracle": None}, "oracle"),
    ({"params": {"k": ("double", None)}}, "类型标记"),
])
def test_register_rejects(scratch_type, over, msg):
    with pytest.raises(ValueError, match=msg):
        reg.register_operator(scratch_type, _desc(**over))
    assert scratch_type not in reg.OPERATORS


def test_register_rejects_missing_and_duplicate(scratch_type):
    d = _desc()
    del d["accumulation"]
    with pytest.raises(ValueError, match="缺字段"):
        reg.register_operator(scratch_type, d)
    with pytest.raises(ValueError, match="已存在"):
        reg.register_operator("cv_distance_bias", _desc())
    with pytest.raises(ValueError):
        reg.unregister_operator("cv_distance_bias")


def test_register_then_derived_and_oracle(scratch_type):
    reg.register_operator(scratch_type, _desc(fusion={"batch": True}, bindable=("k",),
                                              cost={"family": "distance", "size": "one"}))
    assert scratch_type in fusion.FUSIBLE_BATCH_TYPES
    assert scratch_type in executor.FORCE_BLOCK_TYPES
    assert scratch_type not in fusion.GLOBAL_BOUNDARY_TYPES
    assert scratch_type not in reg.ELABORATED_ONLY_TYPES
    out = oracle.evaluate(scratch_type, {"i": 0, "j": 1, "k": 1.0}, np.zeros((4, 3)))
    assert out["energy"] == 0.0 and out["forces"].shape == (4, 3)
    reg.unregister_operator(scratch_type)
    assert scratch_type not in fusion.FUSIBLE_BATCH_TYPES
    assert scratch_type not in executor.FORCE_BLOCK_TYPES
    with pytest.raises(ValueError, match="oracle 不覆盖"):
        oracle.evaluate(scratch_type, {}, np.zeros((4, 3)))
