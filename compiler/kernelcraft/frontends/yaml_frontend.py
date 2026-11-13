"""YAML 前端(SS-1):YAML 只是人写表示,转 dict 后走与 JSON 完全相同的管线,
不维护第二份 schema。PyYAML 不可用或解析失败 = KC-P005(提示改用 JSON)。
"""
from __future__ import annotations

from ..api.diagnostics import d, sorted_unique
from . import step_spec


def load_yaml_text(text, base_dir=".", check_files=True):
    try:
        import yaml
    except ImportError:
        return None, [d("KC-P005", "", "PyYAML 不可用;请使用 JSON 规范形态(SS-1)")]

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        return None, [d("KC-P005", "", f"YAML 解析失败:{e}")]
    if not isinstance(data, dict):
        return None, [d("KC-P005", "", "YAML 顶层必须是映射")]

    spec, diags = step_spec.load_spec_dict(data, base_dir=base_dir, check_files=check_files)
    return spec, sorted_unique(diags)
