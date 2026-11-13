"""draft-07 子集校验器(批次 0;P0 层的唯一实现)。

只实现 step-spec-v0 schema 用到的关键字:type、properties、required、
additionalProperties(false)、items、minItems/maxItems、minimum/exclusiveMinimum、
minLength、const、enum、pattern、本地 $ref(#/definitions/…)、if/then。

错误映射:P001(缺必填)/ P002(未知字段)/ P003(其余形状与取值不符)。

为什么不用 jsonschema 库:D-1 零安装,openmm_dev 没有 jsonschema;本子集
恰好覆盖 schema 文件用到的关键字,schema 文件仍是唯一规范来源。漂移防护:
tests/frontend/test_schema_roundtrip.py 在 jsonschema 可用时交叉验证。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .diagnostics import d

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCHEMA_PATH = REPO_ROOT / "schemas" / "kernelcraft" / "step-spec-v0.schema.json"


def load_schema(path=None):
    p = Path(path) if path is not None else DEFAULT_SCHEMA_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def _type_ok(inst, t):
    if t == "integer":
        return isinstance(inst, int) and not isinstance(inst, bool)
    if t == "number":
        return isinstance(inst, (int, float)) and not isinstance(inst, bool)
    if t == "boolean":
        return isinstance(inst, bool)
    if t == "object":
        return isinstance(inst, dict)
    if t == "array":
        return isinstance(inst, list)
    if t == "string":
        return isinstance(inst, str)
    if t == "null":
        return inst is None
    raise ValueError(f"schema_check 不支持的 type:{t!r}")


def _validate(schema, inst, ptr, root, out):
    if "$ref" in schema:
        node = root
        for part in schema["$ref"][2:].split("/"):
            node = node[part]
        _validate(node, inst, ptr, root, out)
        return

    t = schema.get("type")
    if t is not None and not _type_ok(inst, t):
        out.append(d("KC-P003", ptr, f"类型应为 {t},实际为 {type(inst).__name__}"))
        return

    if "const" in schema and inst != schema["const"]:
        out.append(d("KC-P003", ptr, f"应为常量 {schema['const']!r},实际 {inst!r}"))
    if "enum" in schema and inst not in schema["enum"]:
        out.append(d("KC-P003", ptr, f"应为 {schema['enum']} 之一,实际 {inst!r}"))

    if isinstance(inst, str):
        if "minLength" in schema and len(inst) < schema["minLength"]:
            out.append(d("KC-P003", ptr, f"长度应 ≥ {schema['minLength']}"))
        if "pattern" in schema and re.search(schema["pattern"], inst) is None:
            out.append(d("KC-P003", ptr, f"不匹配模式 {schema['pattern']}"))

    if isinstance(inst, (int, float)) and not isinstance(inst, bool):
        if "minimum" in schema and inst < schema["minimum"]:
            out.append(d("KC-P003", ptr, f"应 ≥ {schema['minimum']},实际 {inst}"))
        if "exclusiveMinimum" in schema and inst <= schema["exclusiveMinimum"]:
            out.append(d("KC-P003", ptr, f"应 > {schema['exclusiveMinimum']},实际 {inst}"))

    if isinstance(inst, dict):
        for k in schema.get("required", ()):
            if k not in inst:
                out.append(d("KC-P001", f"{ptr}/{k}", f"缺必填字段 {k!r}"))
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            for k in inst:
                if k not in props:
                    out.append(d("KC-P002", f"{ptr}/{k}", f"未知字段 {k!r}"))
        for k, v in inst.items():
            if k in props:
                _validate(props[k], v, f"{ptr}/{k}", root, out)

    if isinstance(inst, list):
        if "minItems" in schema and len(inst) < schema["minItems"]:
            out.append(d("KC-P003", ptr, f"元素数应 ≥ {schema['minItems']}"))
        if "maxItems" in schema and len(inst) > schema["maxItems"]:
            out.append(d("KC-P003", ptr, f"元素数应 ≤ {schema['maxItems']}"))
        item = schema.get("items")
        if isinstance(item, dict):
            for i, v in enumerate(inst):
                _validate(item, v, f"{ptr}/{i}", root, out)

    if "allOf" in schema:
        for sub_schema in schema["allOf"]:
            _validate(sub_schema, inst, ptr, root, out)

    if "if" in schema:
        sub = []
        _validate(schema["if"], inst, ptr, root, sub)
        if not sub and "then" in schema:
            _validate(schema["then"], inst, ptr, root, out)


def check(instance, schema=None):
    """返回 Diagnostic 列表(P001/P002/P003);空列表 = 通过 P0。"""
    schema = schema if schema is not None else load_schema()
    out = []
    _validate(schema, instance, "", schema, out)
    return out
