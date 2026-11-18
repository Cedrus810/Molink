"""批次 1 不变量测试(06 §5 I1–I8 中批次 1 可判定项)。

以 c1(bond+lj+cv_distance_bias)与人造 rmsd spec 为对象;期望值按 06 §2.0
落位规则手推(见各测试内注释)。
"""
import json
from pathlib import Path

import pytest

from kernelcraft.analysis.build import build_step_ir
from kernelcraft.frontends import step_spec
from kernelcraft.tools.dump import dot as dot_dump
from kernelcraft.tools.dump import json_ir
from specutil import add_op, base_spec

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "step_specs"


def build_example(name):
    spec, diags = step_spec.load_spec_file(EXAMPLES / name, check_files=False)
    assert diags == [], [x.to_dict() for x in diags]
    return build_step_ir(spec)


@pytest.fixture(scope="module")
def c0():
    return build_example("c0.json")


@pytest.fixture(scope="module")
def c1():
    return build_example("c1.json")


def op_by_name(ir, name):
    return next(o for o in ir["operators"] if o["name"] == name)


def test_i6_user_ops_preserved(c1):
    """I6:用户算子 id/name/params 保持;力类落位 t+1;list 序 = ①–⑥。"""
    assert [o["name"] for o in c1["operators"]] == [
        "vv_v_half", "vv_x", "force_zero", "bond", "lj", "cv_d",
        "vv_v_half2", "energy_reduce", "kinetic_energy"]
    # id 序:用户按 spec 表序,elaborated 接尾(06 §0)
    assert op_by_name(c1, "bond")["id"] == "op-0000"
    assert op_by_name(c1, "lj")["id"] == "op-0001"
    assert op_by_name(c1, "cv_d")["id"] == "op-0002"
    assert op_by_name(c1, "vv_v_half")["id"] == "op-0003"
    assert op_by_name(c1, "energy_reduce")["id"] == "op-0007"
    # 力类落位:读 positions@t+1、写 forces@t+1 atomic_add + partial@t+1
    bond = op_by_name(c1, "bond")
    assert [v["instance"] for v in bond["inputs"]] == ["positions@t+1"]
    assert [v["instance"] for v in bond["outputs"]] == [
        "forces@t+1", "energy_partial_op0@t+1"]
    assert bond["outputs"][0]["mode"] == "atomic_add"
    assert bond["outputs"][1]["mode"] == "reduce"
    assert bond["elaborated"] is False and bond["params"] == {"k": 2500.0, "r0": 0.152}
    # record buffer 落位随算子(t+1),命名 {record}.{算子名}
    assert [v["instance"] for v in op_by_name(c1, "cv_d")["outputs"]] == [
        "forces@t+1", "energy_partial_op2@t+1", "cv_value.cv_d@t+1"]


def test_i6_observer_stays_at_t():
    """I6:observer 保持声明落位(t);力类落位不改 observer。"""
    s = base_spec()
    add_op(s, {
        "name": "rmsd", "type": "rmsd_observer", "kind": "observer",
        "params": {"group": {"indices": [0, 1, 2, 3]}, "ref_file": "ref.npy"},
        "inputs": [{"buffer": "positions", "epoch": "t"}],
        "outputs": [],
    })
    ir = build_step_ir(s)
    rmsd = op_by_name(ir, "rmsd")
    assert [v["instance"] for v in rmsd["inputs"]] == ["positions@t"]
    assert [v["instance"] for v in rmsd["outputs"]] == ["rmsd.rmsd@t"]
    assert [o["name"] for o in ir["operators"]] == [
        "vv_v_half", "vv_x", "force_zero", "bond", "lj", "rmsd",
        "vv_v_half2", "energy_reduce", "kinetic_energy"]  # list 序 ①–⑥;④ 用户算子按 spec 序混排
    assert rmsd["id"] == "op-0002"  # 用户 id 按 spec 表序(bond,lj,rmsd)


def test_i1_reads_defined(c1):
    """I1:每个读实例有产生写或属携带输入。"""
    carried = {"positions@t", "velocities@t", "forces@t", "box@t"}
    for op in c1["operators"]:
        for v in op["inputs"]:
            e = c1["epoch_table"].get(v["instance"])
            assert e is not None, (op["id"], v["instance"])
            assert e["produced_by"] or v["instance"] in carried


def test_epoch_table_kinds(c1):
    """携带输入全集 carried_in;forces@t+1 四写者累积(zero + 三 add)。"""
    kinds = {k: e["kind"] for k, e in c1["epoch_table"].items()}
    for inst in ("positions@t", "velocities@t", "forces@t", "box@t"):
        assert kinds[inst] == "carried_in"
    assert kinds["forces@t+1"] == "in_step"
    assert c1["epoch_table"]["forces@t+1"]["produced_by"] == [
        "op-0000", "op-0001", "op-0002", "op-0005"]
    assert c1["epoch_table"]["forces@t+1"]["consumers"] == ["op-0006"]
    # 半步实例 in_step:产生 vv_v_half,消费 vv_x 与 vv_v_half2
    e = c1["epoch_table"]["velocities_half@t"]
    assert e["produced_by"] == ["op-0003"] and e["consumers"] == ["op-0004", "op-0006"]
    # 产物无计划内消费者:record、box;velocities@t+1 仅被动能观测读(2026-11-13 加)
    assert c1["epoch_table"]["velocities@t+1"]["consumers"] == ["op-0008"]
    assert c1["epoch_table"]["box@t"] == {
        "produced_by": [], "consumers": [], "kind": "carried_in"}


def test_i3_topo_consistent(c1):
    """I3:topo 恰含全部节点一次;每条边 src 在 dst 前。"""
    topo = c1["topo_order"]
    ids = [o["id"] for o in c1["operators"]]
    assert sorted(topo) == sorted(ids) and len(set(topo)) == len(topo)
    pos = {oid: i for i, oid in enumerate(topo)}
    for e in c1["edges"]:
        assert pos[e["src"]] < pos[e["dst"]], e
    # 期望拓扑序(list 序 tie-break;手推)
    assert topo == ["op-0003", "op-0004", "op-0005", "op-0000", "op-0001",
                    "op-0002", "op-0006", "op-0007", "op-0008"]


def test_i7_physical_edges(c1):
    """I7:PHYSICAL 边 V0 全集 = zero→adds + force_boundary(写者→v_half2)。"""
    phys = [(e["src"], e["dst"], e["marker"], e["instance"])
            for e in c1["edges"] if e["type"] == "PHYSICAL"]
    zero = op_by_name(c1, "force_zero")["id"]
    vh2 = op_by_name(c1, "vv_v_half2")["id"]
    assert sorted(phys) == sorted([
        (zero, "op-0000", None, "forces@t+1"),
        (zero, "op-0001", None, "forces@t+1"),
        (zero, "op-0002", None, "forces@t+1"),
        (zero, vh2, "force_boundary", "forces@t+1"),
        ("op-0000", vh2, "force_boundary", "forces@t+1"),
        ("op-0001", vh2, "force_boundary", "forces@t+1"),
        ("op-0002", vh2, "force_boundary", "forces@t+1"),
    ])
    # atomic_add 彼此不建边:op-0000/0001/0002 之间无任何边
    pairs = {(e["src"], e["dst"]) for e in c1["edges"]}
    for a, b in (("op-0000", "op-0001"), ("op-0000", "op-0002"),
                 ("op-0001", "op-0002")):
        assert (a, b) not in pairs and (b, a) not in pairs


def test_effect_matrix_and_policies(c1):
    """效应矩阵/累积策略(R-03/R-07 数据源):forces@t+1 = Zero+3×AtomicAdd,
    policy 集 {atomic};partial 单写者 split_reduce。"""
    m = c1["effect_matrix"]["forces@t+1"]
    assert sorted(m["Zero"]) == ["op-0005"]
    assert sorted(m["AtomicAdd"]) == ["op-0000", "op-0001", "op-0002"]
    assert sorted(m["R"]) == ["op-0006"]
    assert c1["accumulation_policies"]["forces@t+1"] == ["atomic", "zero"]
    # policy 按 view mode 派生:partial=split_reduce、record=overwrite
    assert c1["accumulation_policies"]["energy_partial_op0@t+1"] == ["split_reduce"]
    assert c1["accumulation_policies"]["cv_value.cv_d@t+1"] == ["overwrite"]
    assert c1["alias_same_instance_ops"] == []  # R-05 前置数据:V0 恒空


def test_i4_liveness(c1):
    """I4:区间闭合;携带输入 def=0;关键实例区间与手推一致。"""
    live = c1["liveness"]
    for inst, e in live.items():
        assert e["def"] <= e["last_use"], inst
    assert live["velocities_half@t"] == {
        "def": 0, "last_use": 6, "carried_in": False,
        "lifetime_class": "temporary_stage"}
    assert live["positions@t"]["carried_in"] is True
    assert live["positions@t+1"] == {
        "def": 1, "last_use": 5, "carried_in": False,
        "lifetime_class": "persistent_state"}
    assert live["velocities@t+1"]["def"] == 6  # 供下一 step,计划内无消费
    assert live["box@t"] == {"def": 0, "last_use": 0, "carried_in": True,
                             "lifetime_class": "persistent_state"}


def test_buffers_catalog(c1):
    """buffer 目录:状态 4 + 半步 1 + 各力算子 scratch/record + total。"""
    names = [b["name"] for b in c1["buffers"]]
    assert names == ["positions", "velocities", "forces", "box",
                     "velocities_half", "energy_partial_op0",
                     "energy_partial_op1", "cv_value.cv_d",
                     "energy_partial_op2", "energy_total", "kinetic_energy"]
    rec = next(b for b in c1["buffers"] if b["name"] == "cv_value.cv_d")
    assert rec["memory_space"] == "host_visible"
    assert rec["owner"] == "operator:cv_d" and rec["unit"] == "nm"
    assert rec["lifetime_class"] == "host_visible_output"
    assert all(b["alias_policy"] is None and b["version"] is None
               for b in c1["buffers"])  # V1 预留字段位


def test_i5_dump_deterministic(c1):
    """I5:同 IR 两次 dump 字节一致;JSON 键序/缩进/结尾换行固定。"""
    a = json_ir.dump_json(c1)
    b = json_ir.dump_json(c1)
    assert a == b and a.endswith("\n") and a.splitlines()[0] == "{"
    d1 = dot_dump.dump_dot(c1)
    d2 = dot_dump.dump_dot(c1)
    assert d1 == d2 and d1.startswith("digraph step {")
    # DOT:PHYSICAL 红虚线 7 条;elab 前缀;carried_in 填充
    assert d1.count("style=dashed") == 7
    assert 'label="op-0003\\nelab:vv_v_half"' in d1
    assert '"forces@t" [label="forces@t", shape=ellipse, style=filled, fillcolor=lightgray];' in d1


def test_i8_no_env_in_plan_layer(c1):
    """I8:计划层工件无时戳/路径/主机名;meta 只有 created_by_pass_set。"""
    assert c1["meta"] == {"created_by_pass_set": [
        "elaborate@0", "contract_check@0", "epoch_ssa@0", "effect_alias@0",
        "dag@0", "liveness@0", "verifier@0"]}
    dumped = json_ir.dump_json(c1) + dot_dump.dump_dot(c1)
    for bad in ("/home", "/tmp", "timestamp", "hostname", "2026"):
        assert bad not in dumped, bad


def test_invalid_spec_refused():
    """非法 spec 拒绝构建(build 防线;不静默构造)。"""
    s = base_spec()
    s["operators"][0]["type"] = "harmonic_bond_x"
    with pytest.raises(ValueError, match="KC-P101"):
        build_step_ir(s)


def test_c0_shape(c0):
    """c0(bond+lj):elab id 接尾 op-0002…;无 record buffer。"""
    assert [o["name"] for o in c0["operators"]] == [
        "vv_v_half", "vv_x", "force_zero", "bond", "lj", "vv_v_half2",
        "energy_reduce", "kinetic_energy"]
    assert [b["name"] for b in c0["buffers"]] == [
        "positions", "velocities", "forces", "box", "velocities_half",
        "energy_partial_op0", "energy_partial_op1", "energy_total", "kinetic_energy"]
    assert len(c0["edges"]) == 15  # RAW 10(含 vv_v_half2→kinetic_energy)+ PHYSICAL 5
    assert sum(1 for e in c0["edges"] if e["type"] == "RAW") == 10
    assert sum(1 for e in c0["edges"] if e["type"] == "PHYSICAL") == 5


def test_json_serializable_roundtrip(c1):
    """StepIR 为纯 JSON 数据:dump → load → dump 逐字节一致。"""
    text = json_ir.dump_json(c1)
    back = json.loads(text)
    assert json_ir.dump_json(back) == text
