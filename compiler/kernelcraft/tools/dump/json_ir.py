"""计划层 JSON IR dump(06 §3.1)。

字节级复现(I5/D-6):sort_keys + indent 2 + UTF-8 + 结尾换行;同一 StepIR
两次 dump 逐字节一致。工件不含时戳/路径/主机名(I8——meta 只有
created_by_pass_set)。
"""
from __future__ import annotations

import json


def dump_json(ir):
    return json.dumps(ir, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
