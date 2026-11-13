"""step spec 加载与规范形态(05 §0–§1;SS-1)。

管线:文本 → JSON(P004)→ P0 schema 子集(api.schema_check)→
P1 语义(frontends.validate)→ 诊断(确定性排序)。

canonical_dump 是规范序列化形态:sort_keys + indent 2 + UTF-8 + 结尾换行
(06 §0 序列化纪律;D-6 往返一致)。
"""
from __future__ import annotations

import json
from pathlib import Path

from ..api import schema_check
from ..api.diagnostics import d, sorted_unique
from . import validate as _validate

DEFAULT_SCHEMA_PATH = schema_check.DEFAULT_SCHEMA_PATH


def load_json_text(text):
    """JSON → dict;语法错误返回 KC-P004。"""
    try:
        return json.loads(text), []
    except json.JSONDecodeError as e:
        return None, [d("KC-P004", "", f"JSON 语法错误:{e.msg}(line {e.lineno}, col {e.colno})")]


def load_spec_dict(spec, base_dir=".", check_files=True):
    """dict(已过 JSON 解析)→ P0 + P1。返回 (spec, diagnostics)。"""
    diags = list(schema_check.check(spec))
    diags += _validate.validate_spec(spec, base_dir=base_dir, check_files=check_files)
    return spec, sorted_unique(diags)


def load_spec_text(text, base_dir=".", check_files=True):
    spec, diags = load_json_text(text)
    if spec is None:
        return None, sorted_unique(diags)
    return load_spec_dict(spec, base_dir=base_dir, check_files=check_files)


def load_spec_file(path, check_files=True):
    """从文件加载;base_dir 取 spec 所在目录(P113 相对路径的基准)。"""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as e:
        return None, [d("KC-P004", "", f"无法读取 spec 文件:{e}")]
    return load_spec_text(text, base_dir=p.parent, check_files=check_files)


def canonical_dump(spec):
    return json.dumps(spec, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
