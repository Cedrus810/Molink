"""容差策略文件加载(04 §2.3)。报告引用 policy_id + version + 条目名,不内嵌裸数字。

只读取、不设门:版本号如实写进报告;status 非 calibrated 的条目(tau 为 null)
judge() 返回 None(= 不作判定),由报告分栏说明。
"""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[3] / "tolerance" / "kernelcraft-v0" / "base.json"


class Policy:
    def __init__(self, path=DEFAULT):
        self.path = Path(path)
        d = json.loads(self.path.read_text(encoding="utf-8"))
        self.policy_id, self.version, self.items = d["policy_id"], d["version"], d["items"]

    def ref(self, item):
        """报告里的引用形式:policy_id@version#item。"""
        if item not in self.items:
            raise KeyError(f"容差策略 {self.policy_id} 无条目 {item!r}")
        return f"{self.policy_id}@{self.version}#{item}"

    def judge(self, item, value):
        """value ≤ tau → True;> tau → False;条目未标定(tau None)→ None。"""
        tau = self.items[item]["tau"]
        if tau is None:
            return None
        return bool(value <= tau)
