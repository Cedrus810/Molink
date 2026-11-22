"""黑盒算子(M-D 第二段 D2,docs/PLAN_2026-11-22_MD2_FOUNDATION.md;RFC §1.2):
登记时不声明效应 → 同步边界:不进任何融合组;融合组不跨过它(FL-5);计划里写明原因。无 GPU。"""
import copy

import numpy as np
import pytest

from kernelcraft.analysis import cost, fusion
from kernelcraft.analysis.build import build_step_ir
from kernelcraft.api import operators_registry as reg
from kernelcraft.verification import systems

from fusion.test_cost import CONSTS  # noqa: E402  (tests/ 在 sys.path 上,见 conftest)

OPQ = "test_opaque_force"


def _oracle(params, x, box=None, bonds=(), base_dir=None):
    return {"energy": 0.0, "forces": np.zeros_like(x), "records": {}}


def _opaque_desc(**over):
    d = dict(kind=reg.KIND_FORCE, domain="Global", params={"i": ("int", lambda v: v >= 0)},
             inputs=(("positions", "t"),), outputs=(("forces", "t", "atomic_add"),),
             accumulation="atomic", records=(), cutoff_box=False, oracle=_oracle)
    d.update(over)
    return d


@pytest.fixture
def opaque():
    reg.register_operator(OPQ, _opaque_desc())
    yield OPQ
    reg.unregister_operator(OPQ)


def _spec_with_opaque(after="cvd1", nd=4):
    spec, *_ = systems.cv_md_system(nd, 0)
    ops = [o for o in spec["operators"] if o["type"] != "rmsd_observer"]
    k = next(i for i, o in enumerate(ops) if o["name"] == after) + 1
    ops.insert(k, {"name": "blackbox", "type": OPQ, "kind": "force_provider", "params": {"i": 0},
                   "inputs": [{"buffer": "positions", "epoch": "t"}],
                   "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]})
    spec["operators"] = ops
    spec["contract"]["operators_declared"] = [o["name"] for o in ops]
    return spec


def _names(ir, ids):
    by = {o["id"]: o["name"] for o in ir["operators"]}
    return [by[i] for i in ids]


def test_register_opaque_defaults(opaque):
    e = reg.OPERATORS[opaque]
    assert e["effects"] == (reg.OPAQUE,)
    assert e["fusion"] == {"batch": False, "elementwise": False, "global_boundary": True}
    assert e["cost"] is None
    assert opaque in reg.opaque_types() and opaque in fusion.GLOBAL_BOUNDARY_TYPES
    assert opaque not in fusion.FUSIBLE_BATCH_TYPES


@pytest.mark.parametrize("over, msg", [
    ({"effects": ("Opaque", "Read")}, "不能和其他效应"),
    ({"kind": reg.KIND_OBSERVER, "outputs": ()}, "只允许 force_provider"),
    ({"fusion": {"batch": True}}, "不能声明 fusion"),
    ({"cost": {"family": "distance", "size": "one"}}, "不能声明 cost"),
])
def test_register_opaque_rejects(over, msg):
    with pytest.raises(ValueError, match=msg):
        reg.register_operator(OPQ, _opaque_desc(**over))
    assert OPQ not in reg.OPERATORS


def test_batch_split_at_opaque(opaque):
    ir = build_step_ir(_spec_with_opaque("cvd1"))
    fp = fusion.propose(ir)
    groups = [_names(ir, g["members"]) for g in fp["accepted"]]
    assert ["cvd0", "cvd1"] in groups and ["cvd2", "cvd3"] in groups
    assert not any("blackbox" in g for g in groups)
    assert [o["name"] for o in fp["opaque"]] == ["blackbox"]
    assert "未声明效应" in fp["opaque"][0]["reason"]


def test_fl5_rejects_group_spanning_opaque(opaque):
    ir = build_step_ir(_spec_with_opaque("cvd1"))
    by = {o["name"]: o["id"] for o in ir["operators"]}
    diags = fusion.check_group(ir, "batch", [by[f"cvd{i}"] for i in range(4)])
    assert any(x.code == "KC-F005" for x in diags)
    assert not fusion.check_group(ir, "batch", [by["cvd0"], by["cvd1"]])
    inside = fusion.check_group(ir, "batch", [by["cvd0"], by["blackbox"]])
    assert any(x.code == "KC-F005" for x in inside)


def test_cost_select_never_spans_opaque(opaque):
    ir = build_step_ir(_spec_with_opaque("cvd1", nd=6))
    pos = {oid: i for i, oid in enumerate(ir["topo_order"])}
    p_opq = pos[next(o["id"] for o in ir["operators"] if o["name"] == "blackbox")]
    sel = cost.select(ir, fusion.propose(ir), cost.Model(CONSTS))
    for g in sel["accepted"]:
        ps = [pos[m] for m in g["members"]]
        assert not (min(ps) < p_opq < max(ps)), g
    assert [o["name"] for o in sel["opaque"]] == ["blackbox"]


def test_no_opaque_no_key():
    spec, *_ = systems.cv_md_system(4, 0)
    spec["operators"] = [o for o in spec["operators"] if o["type"] != "rmsd_observer"]
    spec["contract"]["operators_declared"] = [o["name"] for o in spec["operators"]]
    fp = fusion.propose(build_step_ir(copy.deepcopy(spec)))
    assert "opaque" not in fp
