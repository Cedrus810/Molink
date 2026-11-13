"""批次 0 负向用例目录(NT-P;05 §5.2):每码至少一例,外加组合判别用例。

验收 = 全表落网(期望码出现)+ 合法 spec 零误报(末尾正向用例)。
D-7 的 spec 层对应物;IR 层注入(NT-01…NT-09)属批次 2(06 §6)。
"""
import json

import pytest

from kernelcraft.frontends import step_spec
from specutil import N, add_op, base_spec, write_state_files


def run(spec, check_files=False, base_dir="."):
    text = json.dumps(spec)
    return step_spec.load_spec_text(text, base_dir=base_dir, check_files=check_files)


def codes(diags):
    return {x.code for x in diags}


CASES = []


def case(cid, expected):
    def deco(fn):
        CASES.append((cid, expected, fn))
        return fn
    return deco


# ---- P0 层(结构;经 schema 子集) ----

@case("P001-missing-integrator", {"KC-P001"})
def _(s):
    del s["integrator"]


@case("P001-missing-masses", {"KC-P001"})
def _(s):
    del s["system"]["masses"]


@case("P001-pbc-requires-box", {"KC-P001"})
def _(s):
    del s["system"]["box"]  # pbc=true 时 if/then 要求 box


@case("P002-unknown-top-key", {"KC-P002"})
def _(s):
    s["frozen_flavor"] = "vanilla"


@case("P002-unknown-operator-key", {"KC-P002"})
def _(s):
    s["operators"][0]["spin"] = 1


@case("P003-n-as-string", {"KC-P003"})
def _(s):
    s["system"]["n_particles"] = "1024"


@case("P003-schema-version", {"KC-P003"})
def _(s):
    s["schema_version"] = "1"


@case("P003-negative-dt", {"KC-P003"})
def _(s):
    s["integrator"]["dt_ps"] = -0.002


# ---- P1 层(语义) ----

@case("P101-unknown-type", {"KC-P101"})
def _(s):
    s["operators"][0]["type"] = "harmonic_bond_x"


@case("P102-duplicate-name", {"KC-P102"})
def _(s):
    s["operators"][1]["name"] = s["operators"][0]["name"]


@case("P103-read-without-producer", {"KC-P103", "KC-P115"})
def _(s):
    s["operators"][0]["inputs"] = [{"buffer": "velocities", "epoch": "t"}]


@case("P104-t-minus-1", {"KC-P104"})
def _(s):
    s["operators"][0]["inputs"][0]["epoch"] = "t-1"  # V0 不用负偏移


@case("P104-instance-notation-in-field", {"KC-P104"})
def _(s):
    # 实例记法 <buffer>@<epoch> 属 IR/文档层,误入 spec 的 epoch 字段
    s["operators"][0]["inputs"][0]["epoch"] = "positions@t"


@case("P105-wrong-units", {"KC-P105"})
def _(s):
    s["contract"]["units"]["energy"] = "kcal/mol"


@case("P106-negative-k", {"KC-P106"})
def _(s):
    s["operators"][0]["params"]["k"] = -1.0


@case("P106-odd-p", {"KC-P106"})
def _(s):
    add_op(s, {
        "name": "cv_c", "type": "cv_contact_bias", "kind": "force_provider",
        "params": {"group_a": {"indices": [0, 1]}, "group_b": {"indices": [2, 3]},
                   "r0": 0.5, "p": 5, "k": 10.0, "c0": 1.0},
        "inputs": [{"buffer": "positions", "epoch": "t"}],
        "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}],
    })


@case("P106-unknown-param", {"KC-P106"})
def _(s):
    s["operators"][0]["params"]["color"] = "red"


@case("P107-cutoff-exceeds-half-box", {"KC-P107"})
def _(s):
    s["operators"][1]["params"]["cutoff"] = 2.5  # > 3.912/2


@case("P108-bond-index-out-of-range", {"KC-P108"})
def _(s):
    s["system"]["topology"]["bonds"][0] = [0, 99999]


@case("P108-distance-same-atom", {"KC-P108"})
def _(s):
    add_op(s, {
        "name": "cv_d", "type": "cv_distance_bias", "kind": "force_provider",
        "params": {"i": 5, "j": 5, "k": 1.0, "d0": 0.3},
        "inputs": [{"buffer": "positions", "epoch": "t"}],
        "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}],
    })


@case("P108-inline-group-out-of-range", {"KC-P108"})
def _(s):
    add_op(s, {
        "name": "cv_c", "type": "cv_contact_bias", "kind": "force_provider",
        "params": {"group_a": {"indices": [0, 99999]}, "group_b": {"indices": [2, 3]},
                   "r0": 0.5, "p": 6, "k": 10.0, "c0": 1.0},
        "inputs": [{"buffer": "positions", "epoch": "t"}],
        "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}],
    })


@case("P109-declared-missing-entry", {"KC-P109"})
def _(s):
    s["contract"]["operators_declared"].remove("lj")


@case("P109-declared-extra-entry", {"KC-P109"})
def _(s):
    s["contract"]["operators_declared"].append("ghost")


@case("P110-mixed-precision-not-enabled", {"KC-P110"})
def _(s):
    s["contract"]["precision"]["policy"] = "mixed"


@case("P111-wrong-integrator", {"KC-P111"})
def _(s):
    s["integrator"]["type"] = "leapfrog"


@case("P112-handwritten-vv-stage", {"KC-P112"})
def _(s):
    add_op(s, {
        "name": "vvx", "type": "vv_x", "kind": "integrate", "params": {},
        "inputs": [{"buffer": "positions", "epoch": "t"},
                   {"buffer": "velocities_half", "epoch": "t"}],
        "outputs": [{"buffer": "positions", "epoch": "t+1", "mode": "write"}],
    })


@case("P112-handwritten-force-zero", {"KC-P112"})
def _(s):
    add_op(s, {
        "name": "z", "type": "force_zero", "kind": "force_provider", "params": {},
        "inputs": [],
        "outputs": [{"buffer": "forces", "epoch": "t", "mode": "zero"}],
    })


@case("P114-unknown-buffer", {"KC-P114", "KC-P115"})
def _(s):
    s["operators"][0]["inputs"] = [{"buffer": "neighbors", "epoch": "t"}]


@case("P115-wrong-output-mode", {"KC-P115"})
def _(s):
    s["operators"][0]["outputs"][0]["mode"] = "write"


@case("P115-wrong-kind", {"KC-P115"})
def _(s):
    s["operators"][0]["kind"] = "observer"


# ---- 组合判别(05 §5.2) ----

@case("combo-P106-and-P107-same-report", {"KC-P106", "KC-P107"})
def _(s):
    s["operators"][0]["params"]["k"] = -1.0
    s["operators"][1]["params"]["cutoff"] = 2.5


@pytest.mark.parametrize(
    "cid,expected,mutate",
    [pytest.param(cid, exp, fn, id=cid) for cid, exp, fn in CASES],
)
def test_negative_case(cid, expected, mutate):
    s = base_spec()
    mutate(s)
    _spec, diags = run(s)
    got = codes(diags)
    for e in expected:
        assert e in got, f"{cid}: 缺 {e};实际 {sorted(got)}\n" + "\n".join(
            x.to_dict().__repr__() for x in diags)


def test_p104_not_p103_for_bad_epoch_syntax():
    """判别:epoch 字段语法坏(t-1)必须报 P104(语法),不得报 P103(引用)。"""
    s = base_spec()
    s["operators"][0]["inputs"][0]["epoch"] = "t-1"
    _spec, diags = run(s)
    cs = codes(diags)
    assert "KC-P104" in cs and "KC-P103" not in cs


# ---- 文件层(P113;check_files=True)与零误报正向 ----

def test_p113_missing_files(tmp_path):
    (tmp_path / "spec.json").write_text(json.dumps(base_spec()))
    _spec, diags = step_spec.load_spec_file(tmp_path / "spec.json", check_files=True)
    assert "KC-P113" in codes(diags)


def test_p113_state_missing_velocities_member(tmp_path):
    from kernelcraft.api import npylite

    d = write_state_files(tmp_path)
    (d / "state_step0.npz").write_bytes(npylite.npz_bytes({
        "positions": npylite.npy_bytes([0.1] * (3 * N), (N, 3)),
    }))
    (d / "spec.json").write_text(json.dumps(base_spec()))
    _spec, diags = step_spec.load_spec_file(d / "spec.json", check_files=True)
    cs = codes(diags)
    assert "KC-P113" in cs
    assert any("velocities" in x.message for x in diags)


def test_p113_masses_bad_dtype(tmp_path):
    from kernelcraft.api import npylite

    d = write_state_files(tmp_path)
    (d / "masses.npy").write_bytes(npylite.npy_bytes([1, 2, 3], (3,), "<i8"))
    (d / "spec.json").write_text(json.dumps(base_spec()))
    _spec, diags = step_spec.load_spec_file(d / "spec.json", check_files=True)
    assert any(
        x.code == "KC-P113" and "dtype" in x.message for x in diags)


def test_p108_index_file_content(tmp_path):
    from kernelcraft.api import npylite

    d = write_state_files(tmp_path)
    (d / "ga.npy").write_bytes(npylite.npy_bytes([0, 99999999], (2,), "<i8"))
    s = base_spec()
    add_op(s, {
        "name": "cv_c", "type": "cv_contact_bias", "kind": "force_provider",
        "params": {"group_a": {"indices_file": "ga.npy"},
                   "group_b": {"indices": [2, 3]},
                   "r0": 0.5, "p": 6, "k": 10.0, "c0": 1.0},
        "inputs": [{"buffer": "positions", "epoch": "t"}],
        "outputs": [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}],
    })
    (d / "spec.json").write_text(json.dumps(s))
    _spec, diags = step_spec.load_spec_file(d / "spec.json", check_files=True)
    assert "KC-P108" in codes(diags)


def test_positive_with_files_zero_false_alarm(tmp_path):
    """合法 spec + 齐备文件 → 零诊断(合法零误报,03 批次 0 验收)。"""
    d = write_state_files(tmp_path)
    (d / "spec.json").write_text(json.dumps(base_spec()))
    _spec, diags = step_spec.load_spec_file(d / "spec.json", check_files=True)
    assert diags == [], [x.to_dict() for x in diags]


def test_positive_rmsd_observer_zero_false_alarm(tmp_path):
    """rmsd_observer(观测 + 索引文件 + ref)合法形态 → 零诊断。"""
    from kernelcraft.api import npylite

    d = write_state_files(tmp_path)
    (d / "solute.npy").write_bytes(npylite.npy_bytes([0, 1, 2, 3], (4,), "<i8"))
    (d / "ref.npy").write_bytes(npylite.npy_bytes([0.1] * 12, (4, 3)))
    s = base_spec()
    add_op(s, {
        "name": "rmsd", "type": "rmsd_observer", "kind": "observer",
        "params": {"group": {"indices_file": "solute.npy"}, "ref_file": "ref.npy"},
        "inputs": [{"buffer": "positions", "epoch": "t"}],
        "outputs": [],
    })
    (d / "spec.json").write_text(json.dumps(s))
    _spec, diags = step_spec.load_spec_file(d / "spec.json", check_files=True)
    assert diags == [], [x.to_dict() for x in diags]
