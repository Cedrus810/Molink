"""依赖 DAG 构建 + 拓扑序(06 §2.4)。

边规则表(前事件按算子表 list 序在前;实例 = name@epoch):

  write/zero/atomic_add(x@e) → read(x@e)              RAW
  write/zero(x@e) → write/zero(x@e)                   WAW(V0 罕见,规则预留)
  read(x@e) → overwrite-write(x@e)                    WAR(V0 无 overwrite,预留)
  zero(x@e) → atomic_add(x@e)                         PHYSICAL(02 §4)
  力块全部写者(forces@t+1)→ 消费它的 integrator 算子   PHYSICAL(force_boundary)

atomic_add 彼此不建边(交换意图;舍入差由容差策略覆盖,02 §5.5);携带输入
无计划内产生边。R-04 对含 PHYSICAL 边的全图生效(批次 2)。

拓扑序:Kahn,tie-break = 算子表 list 序(01 §3 单 stream 全序的静态对应物);
残余节点非空即环,raise(批次 2 改为诊断输出)。
"""
from __future__ import annotations

import heapq

from ..api import operators_registry as reg
from ..ir import edges as ir_edges
from ..ir import buffers as bufs
from ..ir.step_ir import add_pass

_OVERWRITE = ("write", "zero")


def run(ir):
    by_inst = {}
    for pos, op in enumerate(ir["operators"]):
        for v in op["inputs"]:
            e = by_inst.setdefault(v["instance"], {"w": [], "r": []})
            e["r"].append((pos, op["id"], v["mode"]))
        for v in op["outputs"]:
            e = by_inst.setdefault(v["instance"], {"w": [], "r": []})
            e["w"].append((pos, op["id"], v["mode"]))

    seen = set()
    raw_edges = []

    def add(src, dst, type_, epoch, instance, marker=None):
        key = (src, dst, type_, marker, instance)
        if key not in seen:
            seen.add(key)
            raw_edges.append(ir_edges.make_edge(src, dst, type_, epoch,
                                                instance, marker))

    for inst, ev in by_inst.items():
        _name, epoch = bufs.split_instance(inst)
        # RAW:w/zero/add → read(后者序位更大)
        for wpos, wid, _wm in ev["w"]:
            for rpos, rid, _rm in ev["r"]:
                if rpos > wpos:
                    add(wid, rid, "RAW", epoch, inst)
        # WAW:overwrite → overwrite(后者)
        for wpos, wid, wm in ev["w"]:
            if wm not in _OVERWRITE:
                continue
            for wpos2, wid2, wm2 in ev["w"]:
                if wpos2 > wpos and wm2 in _OVERWRITE:
                    add(wid, wid2, "WAW", epoch, inst)
            # PHYSICAL:zero/overwrite → atomic_add(清零次序,02 §4)
            for wpos2, wid2, wm2 in ev["w"]:
                if wpos2 > wpos and wm2 == "atomic_add":
                    add(wid, wid2, "PHYSICAL", epoch, inst)
        # WAR:read → overwrite(后者)
        for wpos, wid, wm in ev["w"]:
            if wm not in _OVERWRITE:
                continue
            for rpos, rid, _rm in ev["r"]:
                if rpos < wpos:
                    add(rid, wid, "WAR", epoch, inst)

    # force_boundary:forces@t+1 的全部写者 → 消费它的 integrator 算子(vv_v_half2)
    f_inst = bufs.instance("forces", "t+1")
    ev = by_inst.get(f_inst)
    if ev:
        ops_by_id = {op["id"]: op for op in ir["operators"]}
        for _rpos, rid, _rm in ev["r"]:
            if ops_by_id[rid]["kind"] == reg.KIND_INTEGRATE:
                for _wpos, wid, _wm in ev["w"]:
                    add(wid, rid, "PHYSICAL", "t+1", f_inst,
                        marker="force_boundary")

    ir["edges"] = sorted(raw_edges, key=lambda e: (e["src"], e["dst"], e["type"],
                                                   e["marker"] or "",
                                                   e["instance"]))
    ir["topo_order"] = _kahn(ir["operators"], ir["edges"])
    add_pass(ir, "dag")
    return ir


def _kahn(operators, edges):
    list_pos = {op["id"]: i for i, op in enumerate(operators)}
    indeg = {op["id"]: 0 for op in operators}
    succ = {op["id"]: [] for op in operators}
    for e in edges:
        succ[e["src"]].append(e["dst"])
        indeg[e["dst"]] += 1
    heap = [(list_pos[i], i) for i, d in indeg.items() if d == 0]
    heapq.heapify(heap)
    order = []
    while heap:
        _p, i = heapq.heappop(heap)
        order.append(i)
        for j in sorted(succ[i]):
            indeg[j] -= 1
            if indeg[j] == 0:
                heapq.heappush(heap, (list_pos[j], j))
    if len(order) != len(operators):
        leftover = sorted(set(list_pos) - set(order))
        raise ValueError(f"依赖环(Kahn 残余节点):{leftover}(R-04,02 §4)")
    return order


def kahn(operators, edges):
    """公开包装(批次 2 Verifier 复用)。"""
    return _kahn(operators, edges)
