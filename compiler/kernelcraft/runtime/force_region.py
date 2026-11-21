"""力区域计划(M-D 第一段第 1 步;docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md §3.1)。

把一份 step spec 编成"只算力"的计划:不积分、不对换槽,在给定坐标上算一次力和总能量。
做法(与设计稿 §3.1 不同,更简单):不新增 spec 形态,沿用完整编译流程(build_step_ir → fusion.propose
[→ cost.select] → executor.lower),取 lower() 的 boot 表——它就是"在 positions@t 上算力、写 forces@t"
的力块(force_zero + 全部力类算子,融合组也在内)——再接上 step 表里的 energy_reduce。
observer(rmsd_observer)与积分算子不进力区域计划。

export() 产出计划 dict(可 json.dumps),由 abi.module 包装(libkernelcraft_module.so,第 2 步)在 create 时读取,
每次力评估经 kc_exec_forces(ABI 11)在 OpenMM 给的 stream 上发射一遍。run() 是同一份计划的 Python 执行
(ctypes,测试与对照用)。

计划格式(force_region_version 1):
  n_atoms, pbc
  slots:    [{key, nbytes, role, [dtype, data] | [parent, offset]}],role ∈
            positions(double[N,3],每次填入)、forces(double[N,3],力块自己清零)、box(double[3],每次填入;
            pbc 时)、energy(double[1],energy_reduce 写)、static(带初值)、scratch(不需初值)、view(父槽偏移)
  launches: [{op, op_name, label, slots[12], ints[4], dbls[4]}],按发射序
  roles:    {positions, forces, box, energy} → 槽号
  explain:  算子表、融合计划(accepted / rejected 及原因)、kernels_per_region
"""
from __future__ import annotations

import ctypes as C

import numpy as np

from ..analysis import fusion
from ..analysis.build import build_step_ir
from ..backends.cuda import binding_table as bt
from ..ir import buffers as bufs
from . import executor

FORMAT_VERSION = 1
_OP_NAME = {v: k for k, v in bt.OPCODES.items()}


# 可以绑定到 Context 全局参数的 bias 参数,及它们在发射记录 dbls / 融合组静态 dbls 表里的位置
# (executor.lower 与 lowering/templates.pack_* 的布局)。
_UNFUSED_DBL = {"cv_distance_bias": {"k": 0, "d0": 1}, "cv_contact_bias": {"r0": 0, "k": 1, "c0": 2}}
_FUSED_DBL = {"cv_distance_bias": (2, {"k": 0, "d0": 1}), "cv_contact_bias": (3, {"r0": 0, "k": 1, "c0": 2})}


def export(spec, base_dir=None, refs=None, fuse=True, fusion_constraints=None, cost_consts=None,
           globals_map=None):
    """spec:完整 step spec(含 integrator;dt 与质量只用于让 lower() 走通,不进力区域计划)。
    globals_map:{"<算子名>.<参数>": "<Context 全局参数名>"};被绑定的参数每次力评估取全局参数的当前值
    (setParameter 下一次力评估生效,docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md §3.3)。只支持 cv_distance_bias 的 k / d0、
    cv_contact_bias 的 r0 / k / c0。spec 里的值作为默认值记进计划。"""
    n = int(spec["system"]["n_particles"])
    ir = build_step_ir(spec)
    fplan = fusion.propose(ir, fusion_constraints) if fuse else None
    if fplan is not None and cost_consts is not None:
        from ..analysis import cost
        fplan = cost.select(ir, fplan, cost.Model(cost_consts), base_dir=base_dir,
                            constraints=fusion_constraints)
    zeros = np.zeros((n, 3))
    plan = executor.lower(ir, spec, np.ones(n), zeros, zeros, refs=refs, base_dir=base_dir,
                          fusion_plan=fplan)
    er = [(oid, L) for oid, L in plan.step if L.op == bt.OPCODES["energy_reduce"]]
    if len(er) != 1:
        raise ValueError("力区域计划需要恰好一个 energy_reduce")
    launches = list(plan.boot) + er

    used = set()
    for _oid, L in launches:
        used.update(s for s in L.slots if s >= 0)
    for s in list(used):  # 视图的父槽也要
        while s in plan.slot_view:
            s = plan.slot_view[s][0]
            used.add(s)
    old = sorted(used)
    new_of = {s: k for k, s in enumerate(old)}

    role_key = {"positions": "positions@t", "forces": "forces@t", "energy": "energy_total@t+1"}
    if spec["system"]["pbc"]:
        role_key["box"] = "static:box"
    roles = {}
    for r, key in role_key.items():
        if key not in plan.slot_keys or plan.key_slot(key) not in new_of:
            raise ValueError(f"力区域计划缺 {r} 槽({key})")
        roles[r] = new_of[plan.key_slot(key)]

    slots = []
    for s in old:
        key = plan.slot_keys[s]
        d = {"key": key, "nbytes": int(plan.slot_nbytes[s])}
        r = next((r for r, k in roles.items() if k == new_of[s]), None)
        if r is not None:
            d["role"] = r
        elif s in plan.slot_view:
            parent, off = plan.slot_view[s]
            d.update(role="view", parent=new_of[parent], offset=int(off))
        elif s in plan.slot_host:
            a = np.ascontiguousarray(plan.slot_host[s])
            if a.dtype == np.float64:
                d.update(role="static", dtype="float64", data=a.ravel().tolist())
            elif a.dtype == np.int32:
                d.update(role="static", dtype="int32", data=a.ravel().tolist())
            else:
                raise ValueError(f"槽 {key} 的初值类型 {a.dtype} 不支持")
        else:
            d["role"] = "scratch"
        slots.append(d)

    out_launches = []
    for oid, L in launches:
        out_launches.append({
            "op": int(L.op), "op_name": _OP_NAME[L.op], "label": oid,
            "slots": [new_of[s] if s >= 0 else -1 for s in L.slots],
            "ints": [int(v) for v in L.ints], "dbls": [float(v) for v in L.dbls]})

    ops = {o["id"]: o for o in ir["operators"]}
    region_ops = [o for o in ir["operators"]
                  if o["type"] in executor.FORCE_BLOCK_TYPES and not o["elaborated"]]
    kpl = 0
    for d in out_launches:
        name = d["op_name"]
        kpl += (bt.KERNELS_PER_FUSED if name in bt.KERNELS_PER_FUSED else bt.KERNELS_PER_LAUNCH)[name]
    explain = {
        "operators": [{"id": o["id"], "name": o["name"], "type": o["type"]} for o in region_ops],
        "skipped_observers": [o["name"] for o in ir["operators"]
                              if o["kind"] == "observer" and not o["elaborated"]],
        "fusion": None if fplan is None else {
            "accepted": [{"id": g["id"], "kind": g["kind"], "members": g["members"],
                          "lowering": g["lowering"]} for g in fplan.get("accepted", [])],
            "rejected": [{k: g[k] for k in g if k in ("members", "types", "diagnostics", "reason")}
                         for g in fplan.get("rejected", [])],
            "not_lowerable": [{k: g[k] for k in g if k in ("members", "types", "reason")}
                              for g in fplan.get("not_lowerable", [])]},
        "launches": len(out_launches),
        "kernels_per_region": kpl,
    }
    # 全局参数绑定:找到每个被绑定参数在本计划里的位置
    gnames, params = [], []
    fused_of = {}
    for g in (fplan or {}).get("accepted", []):
        for k, m in enumerate(g["members"]):
            fused_of[m] = (g["id"], k)
    by_name = {o["name"]: o for o in ir["operators"] if not o["elaborated"]}
    label_of = {d["label"]: k for k, d in enumerate(out_launches)}
    for qual, gname in (globals_map or {}).items():
        opname, pname = qual.rsplit(".", 1)
        if opname not in by_name:
            raise ValueError(f"globals_map: 没有算子 {opname!r}")
        o = by_name[opname]
        if o["type"] not in _UNFUSED_DBL or pname not in _UNFUSED_DBL[o["type"]]:
            raise ValueError(f"globals_map: {o['type']} 的参数 {pname!r} 不支持绑定全局参数")
        if gname not in gnames:
            gnames.append(gname)
        gi = gnames.index(gname)
        default = float(o["params"][pname])
        if o["id"] in fused_of:
            gid, pos = fused_of[o["id"]]
            stride, off = _FUSED_DBL[o["type"]][0], _FUSED_DBL[o["type"]][1][pname]
            key = f"static:{gid}.dbls"
            slot = next(k for k, d in enumerate(slots) if d["key"] == key)
            params.append({"kind": "static", "slot": slot, "index": stride * pos + off, "global": gi,
                           "default": default, "param": qual})
        else:
            params.append({"kind": "launch", "launch": label_of[o["id"]],
                           "index": _UNFUSED_DBL[o["type"]][pname], "global": gi, "default": default,
                           "param": qual})
    del ops
    return {"force_region_version": FORMAT_VERSION, "abi_version": bt.ABI_VERSION, "n_atoms": n,
            "pbc": bool(spec["system"]["pbc"]), "slots": slots, "launches": out_launches,
            "roles": roles, "globals": gnames, "params": params, "explain": explain}


def write_module_plan(region, path):
    """写成 libkernelcraft_module.so 读的纯文本计划(模块不带 JSON 解析器;double 用 %.17g,往返逐位不变)。
    格式:
      KCREGION 1
      n_atoms <N> pbc <0|1>
      roles <positions> <forces> <energy> <box|-1>
      slots <S>            每行:<role> <nbytes> <parent> <offset> <f64|i32|none> <count> 值…
      launches <L>         每行:<op> s0…s11 i0…i3 d0…d3
      globals <G>          每行一个名字
      params <P>           每行:<launch|static> <发射号或槽号> <下标> <全局参数号>"""
    lines = ["KCREGION 1", f"n_atoms {region['n_atoms']} pbc {int(region['pbc'])}"]
    r = region["roles"]
    lines.append(f"roles {r['positions']} {r['forces']} {r['energy']} {r.get('box', -1)}")
    lines.append(f"slots {len(region['slots'])}")
    for d in region["slots"]:
        parent, off = d.get("parent", -1), d.get("offset", 0)
        if d["role"] == "static":
            dt = "f64" if d["dtype"] == "float64" else "i32"
            vals = " ".join(f"{v:.17g}" if dt == "f64" else str(int(v)) for v in d["data"])
            lines.append(f"{d['role']} {d['nbytes']} {parent} {off} {dt} {len(d['data'])} {vals}")
        else:
            lines.append(f"{d['role']} {d['nbytes']} {parent} {off} none 0")
    lines.append(f"launches {len(region['launches'])}")
    for d in region["launches"]:
        lines.append(" ".join([str(d["op"])] + [str(v) for v in d["slots"]] + [str(v) for v in d["ints"]]
                              + [f"{v:.17g}" for v in d["dbls"]]))
    lines.append(f"globals {len(region['globals'])}")
    lines += list(region["globals"])
    lines.append(f"params {len(region['params'])}")
    for q in region["params"]:
        where = q["launch"] if q["kind"] == "launch" else q["slot"]
        lines.append(f"{q['kind']} {where} {q['index']} {q['global']}")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def _launch_array(region):
    arr = (bt.KCLaunch * max(len(region["launches"]), 1))()
    for k, d in enumerate(region["launches"]):
        L = arr[k]
        L.op = d["op"]
        for i in range(12):
            L.slots[i] = d["slots"][i]
        for i in range(4):
            L.ints[i] = d["ints"][i]
            L.dbls[i] = d["dbls"][i]
    return arr


def run(lib, region, positions, box=None):
    """在默认流上执行一次力区域计划(ctypes;测试与对照用),返回 (forces[N,3], energy)。"""
    n = region["n_atoms"]
    x = np.ascontiguousarray(positions, dtype=np.float64)
    if x.shape != (n, 3):
        raise ValueError(f"positions 形状 {x.shape} ≠ ({n}, 3)")
    slots = region["slots"]
    ptrs = [None] * len(slots)
    owned = []
    try:
        for k, d in enumerate(slots):  # 先分配非视图槽
            if d["role"] == "view":
                continue
            p = C.c_void_p()
            lib.call("kc_malloc", C.byref(p), C.c_size_t(max(d["nbytes"], 8)))
            owned.append(p)
            ptrs[k] = p.value
            if d["role"] == "static":
                a = np.ascontiguousarray(d["data"], dtype=np.float64 if d["dtype"] == "float64" else np.int32)
                lib.call("kc_h2d", C.c_void_p(p.value), a.ctypes.data, C.c_size_t(a.nbytes))
        for k, d in enumerate(slots):
            if d["role"] == "view":
                ptrs[k] = ptrs[d["parent"]] + d["offset"]
        roles = region["roles"]
        lib.call("kc_h2d", C.c_void_p(ptrs[roles["positions"]]), x.ctypes.data, C.c_size_t(x.nbytes))
        if region["pbc"]:
            b = np.ascontiguousarray(box, dtype=np.float64)
            lib.call("kc_h2d", C.c_void_p(ptrs[roles["box"]]), b.ctypes.data, C.c_size_t(24))
        arr = (C.c_void_p * len(ptrs))(*ptrs)
        launches = _launch_array(region)
        lib.call("kc_exec_forces", arr, len(ptrs), launches, len(region["launches"]), None)
        lib.call("kc_sync")
        f = np.empty((n, 3), dtype=np.float64)
        e = np.empty(1, dtype=np.float64)
        lib.call("kc_d2h", f.ctypes.data, C.c_void_p(ptrs[roles["forces"]]), C.c_size_t(f.nbytes))
        lib.call("kc_d2h", e.ctypes.data, C.c_void_p(ptrs[roles["energy"]]), C.c_size_t(8))
        return f, float(e[0])
    finally:
        for p in owned:
            lib.raw("kc_free", C.c_void_p(p.value))
