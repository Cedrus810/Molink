"""诊断对象与 KC-P 码表(05 §5)。

统一诊断对象:{code, severity, pointer(JSON Pointer, RFC 6901), message, ref}。
确定性纪律(D-6):诊断列表经 sorted_unique 后,同一 spec 输入逐项一致。

码分段(05 §5.1):
  KC-P0xx — P0 层(schema/结构);KC-P1xx — P1 层(前端语义);
  KC-E0xx — Verifier(02 §4,批次 2 实现),不在本表。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

ERROR = "error"
WARNING = "warning"

P_CODES = {
    "KC-P001": "缺必填字段",
    "KC-P002": "未知字段",
    "KC-P003": "字段类型/形状/取值不符 schema",
    "KC-P004": "JSON 语法错误",
    "KC-P005": "YAML→JSON 转换失败",
    "KC-P101": "未知算子 type",
    "KC-P102": "算子 name 重复",
    "KC-P103": "epoch 引用解析失败",
    "KC-P104": "epoch 表达式非法",
    "KC-P105": "单位不在允许集",
    "KC-P106": "params 越域",
    "KC-P107": "PBC 下 cutoff 超盒半边长",
    "KC-P108": "原子/组/键索引越界、重复或为空",
    "KC-P109": "operators_declared 与 operators 不一致",
    "KC-P110": "precision.policy: mixed(V0 未启用)",
    "KC-P111": "integrator.type 非 velocity_verlet",
    "KC-P112": "spec 出现仅前端可生成的算子/kind",
    "KC-P113": "外部文件缺失/不可读/形状或 dtype 不符",
    "KC-P114": "引用了推导目录之外的 buffer",
    "KC-P115": "view 接线/kind 与注册表模板不符",
}


@dataclass(frozen=True, order=True)
class Diagnostic:
    """排序键 = (code, pointer, message, severity, ref),保证确定性输出。"""

    code: str
    pointer: str
    message: str
    severity: str = ERROR
    ref: str = ""

    def to_dict(self):
        return asdict(self)


def d(code: str, pointer: str, message: str, ref: str = "") -> Diagnostic:
    """error 级诊断的简写构造器。"""
    return Diagnostic(code=code, pointer=pointer, message=message, ref=ref)


def sorted_unique(diags):
    """去重 + 确定性排序;所有对外出口必须过这里。"""
    return sorted(set(diags))
