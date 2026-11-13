"""Liveness(06 §2.5;仅产 trace 信息,不做地址复用——arena V1,02 §1)。

def = topo 全序中首次产生事件位置;携带输入 def = 0(plan 入口)。
last_use = 最后消费事件位置;无消费者的产物(velocities@t+1 供下一 step、
box@t 由 kernel 隐式读取、record buffer 由边界拷回消费)last_use = def。

区间闭合(def ≤ last_use,I4)由构造保证:last_use 至少取到 def。**本 pass
不做合法性判定**——写后读之类的乱序事件(注入)是 Verifier 判据
(R-03/R-09)的领域,liveness 只如实记录。
"""
from __future__ import annotations

from ..ir import buffers as bufs
from ..ir.step_ir import add_pass, carried_in_instances


def run(ir):
    pos = {op_id: i for i, op_id in enumerate(ir["topo_order"])}
    by_id = {op["id"]: op for op in ir["operators"]}
    events = {}  # inst → [(pos, "def"|"use")]
    for op_id in ir["topo_order"]:
        op = by_id[op_id]
        for v in op["outputs"]:
            events.setdefault(v["instance"], []).append((pos[op_id], "def"))
        for v in op["inputs"]:
            events.setdefault(v["instance"], []).append((pos[op_id], "use"))

    lifetime_by_name = {b["name"]: b["lifetime_class"] for b in ir["buffers"]}
    carried = carried_in_instances()

    live = {}
    for inst in sorted(set(events) | carried):
        evs = events.get(inst, [])
        defs = [p for p, k in evs if k == "def"]
        uses = [p for p, k in evs if k == "use"]
        d0 = min(defs) if defs else 0
        l0 = max(uses) if uses else d0
        live[inst] = {
            "def": d0,
            "last_use": max(l0, d0),  # I4 由构造保证;乱序事件归 Verifier 判
            "carried_in": inst in carried,
            "lifetime_class": lifetime_by_name.get(
                bufs.split_instance(inst)[0]),
        }

    ir["liveness"] = live
    add_pass(ir, "liveness")
    return ir
