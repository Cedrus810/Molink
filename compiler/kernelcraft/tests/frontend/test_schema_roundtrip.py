"""批次 0 正向:schema 往返一致、确定性 dump、YAML 前端、jsonschema 交叉防护。"""
import json
from pathlib import Path

import pytest

from kernelcraft.frontends import step_spec, yaml_frontend

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "step_specs"
EXAMPLE_NAMES = ["c0.json", "c1.json"]


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_example_valid_and_roundtrip(name):
    spec, diags = step_spec.load_spec_file(EXAMPLES / name, check_files=False)
    assert diags == [], [x.to_dict() for x in diags]
    a = step_spec.canonical_dump(spec)
    b = step_spec.canonical_dump(spec)
    assert a == b  # 同输入两次 dump 字节一致(D-6)
    spec2, diags2 = step_spec.load_spec_text(a, check_files=False)
    assert diags2 == [], [x.to_dict() for x in diags2]
    assert step_spec.canonical_dump(spec2) == a  # 往返一致(03 批次 0 验收)


def test_jsonschema_crosscheck():
    """漂移防护:自写 draft-07 子集校验器 ↔ 官方 jsonschema(jsonschema 可用时)。"""
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(step_spec.DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))
    for name in EXAMPLE_NAMES:
        inst = json.loads((EXAMPLES / name).read_text(encoding="utf-8"))
        jsonschema.validate(inst, schema)  # 不应抛异常


def test_yaml_frontend_roundtrip():
    yaml = pytest.importorskip("yaml")
    spec = json.loads((EXAMPLES / "c0.json").read_text(encoding="utf-8"))
    ytext = yaml.safe_dump(spec, sort_keys=True)
    s2, diags = yaml_frontend.load_yaml_text(ytext, check_files=False)
    assert diags == [], [x.to_dict() for x in diags]
    assert step_spec.canonical_dump(s2) == step_spec.canonical_dump(spec)


def test_yaml_malformed_is_p005():
    _spec, diags = yaml_frontend.load_yaml_text("foo: [\n  bar: {", check_files=False)
    assert [x.code for x in diags] == ["KC-P005"]


def test_json_syntax_error_is_p004():
    _spec, diags = step_spec.load_spec_text('{"schema_version": "0",,}')
    assert [x.code for x in diags] == ["KC-P004"]


def test_diagnostics_sorted_and_unique():
    """同一 spec 重复加载,诊断列表逐项一致(确定性出口)。"""
    text = (EXAMPLES / "c1.json").read_text(encoding="utf-8").replace(
        '"cutoff": 0.9', '"cutoff": 2.5'
    ).replace('"k": 2500.0', '"k": -2500.0')
    _s1, d1 = step_spec.load_spec_text(text, check_files=False)
    _s2, d2 = step_spec.load_spec_text(text, check_files=False)
    assert [x.to_dict() for x in d1] == [x.to_dict() for x in d2]
    assert d1 == sorted(d1) and len(d1) == len(set(d1))
