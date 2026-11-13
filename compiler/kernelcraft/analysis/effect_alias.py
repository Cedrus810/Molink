"""效应/别名分析(06 §2.3;R-03/R-05/R-07 的数据源,批次 2 Verifier 消费)。

- effect_matrix:instance × {R, W, AtomicAdd, Reduce, Zero} → op id 列表
  (mode→效应:read→R,write→W,zero→Zero,atomic_add→AtomicAdd,reduce→R)。
- accumulation_policies:每实例写者的累积策略集合,**按 view mode 派生**
  (atomic_add→atomic,reduce→split_reduce,zero→zero,write→overwrite)
  ——算子级 accumulation 字段描述的是力累积策略,同一算子的不同输出
  (力 / energy partial / record)策略不同。R-07 判定(批次 2)在此之上
  进行:{zero, atomic} 是合法 zero_then_sum 组合(02 §3),其余混用即拒。
- alias_same_instance_ops:输入与输出同实例的节点(V0 合法计划恒空;
  R-05 前置数据,注入器可直接造非空 IR)。

确定性:全部输出排序(I5)。
"""
from __future__ import annotations

from ..ir.step_ir import add_pass

_MODE2EFF = {"read": "R", "write": "W", "zero": "Zero",
             "atomic_add": "AtomicAdd", "reduce": "Reduce"}
_MODE2POL = {"atomic_add": "atomic", "reduce": "split_reduce",
             "zero": "zero", "write": "overwrite"}
_EFF_KEYS = ("R", "W", "AtomicAdd", "Reduce", "Zero")


def _empty_entry():
    return {k: [] for k in _EFF_KEYS}


def run(ir):
    matrix = {}
    policies = {}
    alias_ops = set()
    for op in ir["operators"]:
        in_insts, out_insts = set(), set()
        for v in op["inputs"]:
            e = matrix.setdefault(v["instance"], _empty_entry())
            e[_MODE2EFF[v["mode"]]].append(op["id"])
            in_insts.add(v["instance"])
        for v in op["outputs"]:
            e = matrix.setdefault(v["instance"], _empty_entry())
            e[_MODE2EFF[v["mode"]]].append(op["id"])
            out_insts.add(v["instance"])
            policies.setdefault(v["instance"], set()).add(_MODE2POL[v["mode"]])
        if in_insts & out_insts:
            alias_ops.add(op["id"])

    ir["effect_matrix"] = {
        inst: {k: sorted(e[k]) for k in _EFF_KEYS}
        for inst, e in sorted(matrix.items())
    }
    ir["accumulation_policies"] = {
        inst: sorted(p) for inst, p in sorted(policies.items())
    }
    ir["alias_same_instance_ops"] = sorted(alias_ops)
    add_pass(ir, "effect_alias")
    return ir
