"""Epoch SSA 指派(06 §2.2;02 §2)。

相对 epoch 计划:实例 = name@epoch(epoch ∈ {t, t+1});版本由落位显式给定,
本 pass 产出 epoch_table(每实例 produced_by / consumers / kind)。携带输入
(05 §2)预置;有 produced_by 的实例 kind=in_step。

同名实例多写者 = 累积模式(zero + atomic_add),交 R-03/R-07(批次 2)复查;
两个 overwrite 写同一实例才是结构冲突——V0 合法计划不出现,出现即内部 bug
或注入(raise)。
"""
from __future__ import annotations

from ..ir.step_ir import add_pass, carried_in_instances


def run(ir):
    table = {}
    for inst in carried_in_instances():
        table[inst] = {"produced_by": [], "consumers": [], "kind": "carried_in"}

    overwrite_writers = {}
    for op in ir["operators"]:
        for v in op["inputs"]:
            e = table.setdefault(v["instance"],
                                 {"produced_by": [], "consumers": [],
                                  "kind": "carried_in"})
            e["consumers"].append(op["id"])
        for v in op["outputs"]:
            e = table.setdefault(v["instance"],
                                 {"produced_by": [], "consumers": [],
                                  "kind": "carried_in"})
            e["produced_by"].append(op["id"])
            if v["mode"] in ("write", "zero"):
                overwrite_writers.setdefault(v["instance"], []).append(op["id"])

    for inst, writers in overwrite_writers.items():
        if len(writers) > 1:
            raise ValueError(f"结构冲突:同一实例 {inst} 有两个 overwrite 写者"
                             f"{writers}(02 §2 规则 2)")

    for e in table.values():
        if e["produced_by"]:
            e["kind"] = "in_step"
        e["produced_by"].sort()
        e["consumers"].sort()

    ir["epoch_table"] = {k: table[k] for k in sorted(table)}
    add_pass(ir, "epoch_ssa")
    return ir
