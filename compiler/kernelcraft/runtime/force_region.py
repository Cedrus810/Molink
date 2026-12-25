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
            positions(double[N,3],每次填入)、forces(double[N,3],力块自己清零)、box(double[6] 约化三斜盒 {ax,by,cz,bx,cx,cy},ABI 14;每次填入;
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
from ..api import operators_registry as reg
from ..backends.cuda import binding_table as bt
from ..ir import buffers as bufs
from . import executor

FORMAT_VERSION = 1
_OP_NAME = {v: k for k, v in bt.OPCODES.items()}


# 哪些参数可以绑定 Context 全局参数:注册表 bindable(D1);它们在发射记录 dbls / 融合组静态 dbls 表里的位置:
# binding_table.DBL_LAYOUT(executor.lower 与 lowering/templates.pack_* 的布局)。
def _bind_layout(op_type, pname):
    """(未融合时 dbls 下标, 融合组静态表步长, 融合组内偏移);不可绑定时 None。"""
    if pname not in reg.OPERATORS[op_type].get("bindable", ()) or op_type not in bt.DBL_LAYOUT:
        return None
    lay = bt.DBL_LAYOUT[op_type]
    if pname not in lay["unfused"] or pname not in lay["fused"]:
        return None
    return lay["unfused"][pname], lay["fused_stride"], lay["fused"][pname]


def _choose_torsion_cse(ir, fplan, cost_consts, base_dir):
    """torsion_cse="auto"(2026-12-16,docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md 底座 TODO P1.3):对每个 lowering 为
    kc_tpl_torsion_batch、且有重复二面角的融合组,用 cost model 比较 batch(k 个成员)与共享模板(ng 个分组,一个分组一个
    warp),选预测更快的。cost_consts 里没有 tors / tsh 标定时回退 batch(与默认 torsion_cse=False 相同)。
    返回 ({组 id: 是否用共享模板}, [每组的选择记录])。实际求值次数由 explain.cse.lowered 记录。"""
    import math as _m

    from ..lowering import templates as _tpl
    model = None
    if cost_consts is not None:
        from ..analysis import cost
        model = cost.Model(cost_consts)
    ops = {o["id"]: o for o in ir["operators"]}
    decide, choice = {}, []
    # 2026-12-16(P2.3):cost.select(torsion_share)在划分里已经选了共享模板的子组,照录选择与预测
    acc = {tuple(g["members"]): g["id"] for g in (fplan or {}).get("accepted", [])}
    for dcs in (fplan or {}).get("decisions", []):
        if not dcs.get("torsion_share"):
            continue
        for sg in dcs["subgroups"]:
            if sg["chosen"] != "kc_tpl_torsion_shared":
                continue
            o = sg["options_us"]
            choice.append({"group": acc.get(tuple(sg["members"])), "requested": len(sg["members"]),
                           "unique": len(sg["sizes"]),
                           "warps": sum(_m.ceil(s / _tpl.TSH_MAX) for s in sg["sizes"]),
                           "options_us": {"kc_tpl_torsion_batch": o.get("kc_tpl_torsion_batch"),
                                          "kc_tpl_torsion_shared": o["kc_tpl_torsion_shared"]},
                           "chosen": "kc_tpl_torsion_shared",
                           "why": f"划分搜索里选定(cost.select torsion_share):共享模板预测 {o['kc_tpl_torsion_shared']:.2f} µs"
                                  + (f" < batch {o['kc_tpl_torsion_batch']:.2f} µs" if "kc_tpl_torsion_batch" in o else "")})
    for g in (fplan or {}).get("accepted", []):
        if g.get("lowering") != "kc_tpl_torsion_batch":
            continue
        prm = [ops[m]["params"] for m in g["members"]]
        groups = _tpl.torsion_groups(prm, base_dir)
        k, u = len(prm), len(groups)
        if u == k:
            continue
        ng = sum(_m.ceil(len(mem) / _tpl.TSH_MAX) for _a, mem in groups)
        rec = {"group": g["id"], "requested": k, "unique": u, "warps": ng}
        if model is not None and model.has("tors") and model.has("tsh"):
            tb, tsh = model.torsion_batch(k), model.torsion_shared(ng)
            use = tsh < tb
            rec.update(options_us={"kc_tpl_torsion_batch": tb, "kc_tpl_torsion_shared": tsh},
                       chosen="kc_tpl_torsion_shared" if use else "kc_tpl_torsion_batch",
                       why=(f"共享模板预测 {tsh:.2f} µs < batch {tb:.2f} µs" if use else
                            f"batch 预测 {tb:.2f} µs ≤ 共享模板 {tsh:.2f} µs"))
        else:
            use = False
            rec.update(options_us=None, chosen="kc_tpl_torsion_batch",
                       why="没有共享模板 / batch 的标定(cost_consts 缺 tsh 或 tors):回退 batch")
        decide[g["id"]] = use
        choice.append(rec)
    return decide, choice


def export(spec, base_dir=None, refs=None, fuse=True, fusion_constraints=None, cost_consts=None,
           globals_map=None, alternatives=None, module_overhead_us=0.0, torsion_cse=False, cse=False,
           memory=None):
    """spec:完整 step spec(含 integrator;dt 与质量只用于让 lower() 走通,不进力区域计划)。
    globals_map:{"<算子名>.<参数>": "<Context 全局参数名>"};被绑定的参数每次力评估取全局参数的当前值
    (setParameter 下一次力评估生效,docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md §3.3)。只支持 cv_distance_bias 的 k / d0、
    cv_contact_bias 的 r0 / k / c0。spec 里的值作为默认值记进计划。
    torsion_cse:False(默认,batch)/ True(有重复二面角就用共享模板)/ "auto"(2026-12-16:按 cost model 逐组选,
    需要 cost_consts 里有 tors 与 tsh 的标定,否则回退 batch;选择与理由写进 explain.cse.choice)。
    cse(2026-12-16,P2.1 / P2.3):False(默认,计划同之前)/ True / "auto"。开启时 cv_bias、cv_table_bias、cv_rmsd_bias
    合成 cvgroup(一次 kc_tpl_cv_group 发射,同一 CV 只算一次,多个偏置共用);有 cost_consts 时由 cost model 决定分不分组、
    与组内共用二面角的 cv_torsion_bias 并不并进来,并把二面角共享模板放进划分搜索(cost.select torsion_share)。
    没有 cost_consts 时按合法性分组,二面角组不变。
    memory(2026-12-16,P2.2):None(默认,每个槽单独分配,计划同之前)/ "arena":中间缓冲按存活区间打包进一块 arena
    (pack_scratch_arena;导出时用 verify_scratch_arena 独立复核),字节数写进 explain.memory。
    alternatives / module_overhead_us(D4):给了 alternatives(且有 cost_consts)时,计划解释里加 backend_choice:
    KERNELCRAFT 融合 / 不融合 / 备选后端三方的预测与选择(cost.choose_backend)。导出本身不因选择而改变。"""
    n = int(spec["system"]["n_particles"])
    ir = build_step_ir(spec)
    fplan = (fusion.propose(ir, fusion_constraints, cvgroup=bool(cse), base_dir=base_dir, refs=refs) if cse else
             fusion.propose(ir, fusion_constraints)) if fuse else None
    if fplan is not None and cost_consts is not None:
        from ..analysis import cost
        fplan = cost.select(ir, fplan, cost.Model(cost_consts), base_dir=base_dir,
                            constraints=fusion_constraints,
                            torsion_share=bool(cse == "auto" or torsion_cse == "auto"), refs=refs,
                            pbc=bool(spec["system"]["pbc"]))
    cse_choice = None
    if torsion_cse == "auto":  # 2026-12-16 (P1.3): per fused torsion group, batch vs shared template by the cost model
        torsion_cse, cse_choice = _choose_torsion_cse(ir, fplan, cost_consts, base_dir)
    zeros = np.zeros((n, 3))
    plan = executor.lower(ir, spec, np.ones(n), zeros, zeros, refs=refs, base_dir=base_dir,
                          fusion_plan=fplan, torsion_cse=torsion_cse)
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
        elif key.startswith("table:"):  # ABI 15:运行期可替换的系数表(OpenMM 里映射到 MOLINKForce 的同名表)
            a = np.ascontiguousarray(plan.slot_host[s], dtype=np.float64)
            d.update(role="table", name=key[len("table:"):], dtype="float64", data=a.ravel().tolist())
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
    if alternatives is not None and cost_consts is not None:
        from ..analysis import cost
        explain["backend_choice"] = cost.choose_backend(cost.Model(cost_consts), ir, fplan, n,
                                                        module_overhead_us, alternatives, base_dir)
    cvd = [d for d in (fplan or {}).get("decisions", []) if d["kind"] in ("cvgroup", "cvgroup_join")]
    if cvd:  # 2026-12-22(D4):cv_group 分不分组、二面角并不并入的预测与理由(只有给了 cost_consts 且开了 cse 才有)
        ids = {o["id"]: o["name"] for o in ir["operators"]}
        explain["cv_group_decisions"] = [{**d, "members": [ids[m] for m in d.get("members", d.get("candidates", []))]}
                                         for d in cvd]
    from ..analysis import cse
    rep = cse.report(ir, spec["system"]["pbc"], base_dir, types=reg.force_block_types())
    if rep["duplicated"]:  # D3:只在有重复共享项时写进计划解释
        lowered = {gid: d["cse"] for gid, d in plan.fused.items() if "cse" in d}
        if lowered:  # ABI 13(2026-12-08):哪些共享项真的在发射里只算一次了(其余种类仍只报告)
            rep = {**rep, "lowered": dict(sorted(lowered.items()))}
        if cse_choice:  # 2026-12-16 (P1.3): torsion_cse="auto" 的逐组选择、各模板预测与理由
            rep = {**rep, "choice": cse_choice}
        explain["cse"] = rep
    opq = [o["name"] for o in region_ops if reg.is_opaque(o["type"])]
    if opq:  # D2:黑盒单独发射,不参与融合(没有黑盒时不出现这个键,计划与 D1 前逐字节相同)
        explain["opaque"] = [{"name": nm, "reason": "未声明效应(黑盒,RFC §1.2):同步边界,没有参与融合,单独发射"}
                             for nm in opq]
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
        lay = _bind_layout(o["type"], pname)
        if lay is None:
            raise ValueError(f"globals_map: {o['type']} 的参数 {pname!r} 不支持绑定全局参数")
        if gname not in gnames:
            gnames.append(gname)
        gi = gnames.index(gname)
        default = float(o["params"][pname])
        if o["id"] in fused_of:
            gid, pos = fused_of[o["id"]]
            stride, off = lay[1], lay[2]
            key = f"static:{gid}.dbls"
            slot = next(k for k, d in enumerate(slots) if d["key"] == key)
            idx = stride * pos + off
            if plan.fused.get(gid, {}).get("symbol") == "kc_tpl_cv_group":  # ABI 16:消费者表从 4U 起,每个 20 个 double
                from ..lowering import templates as _tpl
                idx = plan.fused[gid]["consumer_dbl_base"] + 20 * pos + _tpl.CVG_CONSUMER_DBL[pname]
            params.append({"kind": "static", "slot": slot, "index": idx, "global": gi,
                           "default": default, "param": qual})
        else:
            params.append({"kind": "launch", "launch": label_of[o["id"]],
                           "index": lay[0], "global": gi, "default": default,
                           "param": qual})
    del ops
    tables = {d["name"]: {"slot": k, "count": len(d["data"])} for k, d in enumerate(slots) if d["role"] == "table"}
    if tables:  # ABI 15:没有表时不出现这个键,计划与 ABI 14 相同
        explain["tables"] = {nm: t["count"] for nm, t in tables.items()}
    out = {"force_region_version": FORMAT_VERSION, "abi_version": bt.ABI_VERSION, "n_atoms": n,
           "pbc": bool(spec["system"]["pbc"]), "slots": slots, "launches": out_launches,
           "roles": roles, "globals": gnames, "params": params, "explain": explain}
    if tables:
        out["tables"] = tables
    if memory == "arena":
        packed, _rep = pack_scratch_arena(out)
        bad = verify_scratch_arena(packed, out)
        if bad:  # 内部一致性(打包算法自身的错),不是对用户输入的判据
            raise RuntimeError("pack_scratch_arena 复核不通过:" + "; ".join(bad))
        return packed
    if memory not in (None, "arena"):
        raise ValueError(f"memory = {memory!r}:只支持 None 或 \"arena\"")
    return out


def _region_events(region):
    """力区域发射表上每个父槽的事件 [(发射序, 'def'|'use')](角色表同 lowering/memory._ROLES;视图算到父槽)。"""
    from ..lowering import memory as _mem
    slots = region["slots"]

    def parent(s):
        while slots[s]["role"] == "view":
            s = slots[s]["parent"]
        return s
    ev = {}
    for pos, d in enumerate(region["launches"]):
        roles = _mem._ROLES[d["op_name"]]
        for k, s in enumerate(d["slots"]):
            if s < 0:
                continue
            p = parent(s)
            r = roles.get(k, "R")
            kind = "def" if (r in ("W", "S") and slots[s]["role"] != "view") else "use"
            ev.setdefault(p, []).append((pos, kind))
    return ev, parent


def _scratch_intervals(region):
    """可打包的父槽(role scratch:没有初值、不是位置 / 力 / 能量 / 盒 / 静态 / 表)的存活区间 {槽: (起, 止)}。
    力区域每次求值从头跑一遍:首个事件是 def 的槽,区间 = [首个事件, 最后事件];首个事件是 use 的(要读上一次留下的值,
    或部分写进共享块,如能量分量块)整段存活 [-1, L]。没有任何事件的 scratch 槽也整段存活(保守)。"""
    ev, _parent = _region_events(region)
    L = len(region["launches"])
    out = {}
    for s, d in enumerate(region["slots"]):
        if d["role"] != "scratch":
            continue
        e = sorted(ev.get(s, []))
        if not e or e[0][1] == "use":
            out[s] = (-1, L)
        else:
            out[s] = (e[0][0], e[-1][0])
    return out


def pack_scratch_arena(region):
    """P2.2(2026-12-16):力区域计划里的中间缓冲(scratch 父槽)按存活区间打包进一块 arena。区间不相交的槽可以共用地址;
    按字节数从大到小贪心找最低的对齐偏移(同 lowering/memory.plan_memory:≥ 256 字节对齐 256,其余 16)。
    做法:新增一个 scratch 槽 arena:scratch,被打包的槽改成它的视图(模块与 Prepared 早就支持视图,C 侧不用改);
    原来以被打包槽为父的视图改指 arena,偏移相加。返回新计划(不改入参)与报告;复核见 verify_scratch_arena。"""
    import copy as _copy
    from ..lowering import memory as _mem
    iv = _scratch_intervals(region)
    out = _copy.deepcopy(region)
    slots = out["slots"]
    size = {s: _mem._align(max(slots[s]["nbytes"], 8)) for s in iv}
    placed, off = [], {}
    for s in sorted(iv, key=lambda s: (-size[s], s)):
        a0, a1 = iv[s]
        for o in sorted({0} | {off[q] + size[q] for q in off}):
            if all(not (o < off[q] + size[q] and off[q] < o + size[s]) for q in off
                   if iv[q][0] <= a1 and a0 <= iv[q][1]):
                break
        off[s] = o
    arena = max((off[s] + size[s] for s in off), default=0)
    before = int(sum(max(slots[s]["nbytes"], 8) for s in iv))
    # 不打包时每个槽一次 cudaMalloc,每块至少按 256 字节对齐占用(cudaMalloc 的对齐保证)
    before_alloc = int(sum((max(slots[s]["nbytes"], 8) + 255) // 256 * 256 for s in iv))
    rep = {"scratch_slots": len(iv), "before_bytes": before, "before_alloc_bytes": before_alloc,
           "arena_bytes": int(arena)}
    if not iv:
        out["explain"]["memory"] = rep
        return out, rep
    a = len(slots)
    slots.append({"key": "arena:scratch", "nbytes": int(arena), "role": "scratch"})
    for k, d in enumerate(slots[:a]):
        if d["role"] == "view" and d["parent"] in off:
            d["parent"], d["offset"] = a, int(d["offset"]) + int(off[d["parent"]])
    for s, o in off.items():
        slots[s].update(role="view", parent=a, offset=int(o))
    out["explain"]["memory"] = rep
    return out, rep


def verify_scratch_arena(packed, original):
    """独立复核:从原计划的发射表重算区间,检查 arena 里地址重叠的两个槽区间不相交。返回问题列表(空 = 通过)。"""
    iv = _scratch_intervals(original)
    slots = packed["slots"]
    bad = []
    items = [(s, slots[s]["offset"], max(original["slots"][s]["nbytes"], 8)) for s in iv]
    arena = next((k for k, d in enumerate(slots) if d["key"] == "arena:scratch"), None)
    for s, o, nb in items:
        if slots[s].get("parent") != arena or o + nb > slots[arena]["nbytes"]:
            bad.append(f"{original['slots'][s]['key']}: 不在 arena 内")
    for i, (x, ox, nx) in enumerate(items):
        for y, oy, ny in items[i + 1:]:
            if ox < oy + ny and oy < ox + nx and iv[x][0] <= iv[y][1] and iv[y][0] <= iv[x][1]:
                bad.append(f"{original['slots'][x]['key']} 与 {original['slots'][y]['key']} 地址重叠且区间相交 "
                           f"{iv[x]} / {iv[y]}")
    return bad


# ---------------------------------------------------------------- 计划缓存(P2.5,2026-12-16)
PLAN_CACHE_FORMAT = 1
_COMPILER_DIRS = ("analysis", "lowering", "api", "frontends", "ir")
_COMPILER_FILES = ("runtime/force_region.py", "runtime/executor.py", "backends/cuda/binding_table.py")


def _jsonify(v):
    if isinstance(v, np.ndarray):
        return {"ndarray": list(v.shape), "dtype": str(v.dtype), "data": v.ravel().tolist()}
    if isinstance(v, dict):
        return {str(k): _jsonify(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (list, tuple)):
        return [_jsonify(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def _file_stat(path):
    import os
    try:
        st = os.stat(path)
        return [int(st.st_size), int(st.st_mtime_ns)]
    except OSError:
        return None


def _referenced_files(spec, base_dir):
    """spec 里算子引用的文件(*_file、表的 indices_file)→ {相对路径: [字节数, mtime_ns] 或 None(不存在)}。"""
    import os
    out = {}

    def walk(v):
        if isinstance(v, dict):
            for k, x in v.items():
                if (k.endswith("_file") or k.startswith("ref_file") or k.startswith("frames_file")
                        or k.startswith("weights_file") or k.startswith("coeff_file")) and isinstance(x, str):
                    out[x] = _file_stat(os.path.join(base_dir or ".", x))
                else:
                    walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
    walk(spec.get("operators", []))
    return dict(sorted(out.items()))


def _compiler_stats():
    """KERNELCRAFT 编译器源码(分析 / lowering / 注册表 / 前端 / IR / 本文件 / 执行器 lowering / 绑定表)的
    {相对路径: [字节数, mtime_ns]}:改了编译器,缓存的计划就失效。"""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    out = {}
    for d in _COMPILER_DIRS:
        for f in sorted((root / d).glob("*.py")):
            out[f"{d}/{f.name}"] = _file_stat(f)
    for f in _COMPILER_FILES:
        out[f] = _file_stat(root / f)
    return out


def plan_cache_key(spec, base_dir=None, refs=None, **kw):
    """缓存键:各字段原样保存,读缓存时逐字段比对(不用 hash,同 analysis/calib_cache.py 的规则)。"""
    return {"format": PLAN_CACHE_FORMAT, "abi_version": bt.ABI_VERSION, "spec": _jsonify(spec),
            "options": _jsonify(kw), "refs": _jsonify(refs or {}), "files": _referenced_files(spec, base_dir),
            "compiler": _compiler_stats()}


def _key_diff(a, b):
    diff = []
    for k in sorted(set(a) | set(b)):
        if a.get(k) == b.get(k):
            continue
        if isinstance(a.get(k), dict) and isinstance(b.get(k), dict) and k in ("files", "compiler", "options"):
            sub = sorted(x for x in set(a[k]) | set(b[k]) if a[k].get(x) != b[k].get(x))
            diff.append(f"{k}: {sub[:6]}{' …' if len(sub) > 6 else ''}")
        else:
            diff.append(k)
    return diff


def cached_export(spec, cache_path, base_dir=None, refs=None, log=print, **kw):
    """P2.5(2026-12-16):带缓存的 export。cache_path 里有缓存、且键(spec、选项、refs、引用文件的字节数与 mtime、
    编译器源码的字节数与 mtime、ABI 版本)逐字段一致时直接用缓存的计划;否则重新导出并写缓存,日志写明哪些字段不同。
    返回 (region, info);info = {"action": "loaded" | "exported", "reason"}。"""
    import json as _json
    import os
    key = plan_cache_key(spec, base_dir, refs, **kw)
    reason = "没有缓存"
    if os.path.isfile(cache_path):
        try:
            with open(cache_path, encoding="utf-8") as fh:
                data = _json.load(fh)
            d = _key_diff(data.get("key", {}), key)
            if not d:
                log(f"[kernelcraft plan cache] 读缓存 {cache_path}(键逐字段一致)")
                return data["region"], {"action": "loaded", "reason": None}
            reason = "键不同:" + "; ".join(d)
        except (OSError, ValueError, KeyError) as e:
            reason = f"缓存读不了({type(e).__name__}: {e})"
    log(f"[kernelcraft plan cache] 重新导出:{reason}")
    region = export(spec, base_dir=base_dir, refs=refs, **kw)
    tmp = f"{cache_path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        _json.dump({"key": key, "region": region}, fh)
    os.replace(tmp, cache_path)
    return region, {"action": "exported", "reason": reason}


def write_module_plan(region, path):
    """写成 libkernelcraft_module.so 读的纯文本计划(模块不带 JSON 解析器;double 用 %.17g,往返逐位不变)。
    格式:
      KCREGION 1
      n_atoms <N> pbc <0|1>
      roles <positions> <forces> <energy> <box|-1>
      slots <S>            每行:<role> <nbytes> <parent> <offset> <f64|i32|none> <count> 值…
                           role = table:<名字>(ABI 15):系数表,初值同静态槽;模块在 create JSON 有同名运行期表时
                           改读那张表(MOLINKForce.addTable / setTableValues),否则用这里的初值
      launches <L>         每行:<op> s0…s11 i0…i3 d0…d3
      globals <G>          每行一个名字
      params <P>           每行:<launch|static> <发射号或槽号> <下标> <全局参数号>
      explain <K>          可选(D5):K 行说明(后端选择 / 自跑 benchmark 的结果),模块 create 时打印到 stderr;
                           region 里有 "explain_lines" 才写。旧模块读到 params 就停,不受影响。"""
    lines = ["KCREGION 1", f"n_atoms {region['n_atoms']} pbc {int(region['pbc'])}"]
    r = region["roles"]
    lines.append(f"roles {r['positions']} {r['forces']} {r['energy']} {r.get('box', -1)}")
    lines.append(f"slots {len(region['slots'])}")
    for d in region["slots"]:
        parent, off = d.get("parent", -1), d.get("offset", 0)
        if d["role"] in ("static", "table"):
            dt = "f64" if d["dtype"] == "float64" else "i32"
            vals = " ".join(f"{v:.17g}" if dt == "f64" else str(int(v)) for v in d["data"])
            role = d["role"] if d["role"] == "static" else f"table:{d['name']}"  # ABI 15;旧模块把它当静态槽
            lines.append(f"{role} {d['nbytes']} {parent} {off} {dt} {len(d['data'])} {vals}")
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
    ex = [str(x).replace("\n", " ") for x in region.get("explain_lines", [])]
    if ex:
        lines.append(f"explain {len(ex)}")
        lines += ex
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


class Prepared:
    """一份力区域计划在 GPU 上的常驻实例:槽只分配、上传一次,之后可反复发射(D4 / D5 的计时用;run() 也走它)。"""

    def __init__(self, lib, region):
        self.lib, self.region = lib, region
        slots = region["slots"]
        self.ptrs = [None] * len(slots)
        self.owned = []
        try:
            for k, d in enumerate(slots):  # 先分配非视图槽
                if d["role"] == "view":
                    continue
                p = C.c_void_p()
                lib.call("kc_malloc", C.byref(p), C.c_size_t(max(d["nbytes"], 8)))
                self.owned.append(p)
                self.ptrs[k] = p.value
                if d["role"] in ("static", "table"):
                    a = np.ascontiguousarray(d["data"], dtype=np.float64 if d["dtype"] == "float64" else np.int32)
                    lib.call("kc_h2d", C.c_void_p(p.value), a.ctypes.data, C.c_size_t(a.nbytes))
            for k, d in enumerate(slots):
                if d["role"] == "view":
                    self.ptrs[k] = self.ptrs[d["parent"]] + d["offset"]
        except Exception:
            self.close()
            raise
        self.arr = (C.c_void_p * len(self.ptrs))(*self.ptrs)
        self.launches = _launch_array(region)

    def set_inputs(self, positions, box=None):
        n = self.region["n_atoms"]
        x = np.ascontiguousarray(positions, dtype=np.float64)
        if x.shape != (n, 3):
            raise ValueError(f"positions 形状 {x.shape} ≠ ({n}, 3)")
        roles = self.region["roles"]
        self.lib.call("kc_h2d", C.c_void_p(self.ptrs[roles["positions"]]), x.ctypes.data, C.c_size_t(x.nbytes))
        if self.region["pbc"]:
            b = bt.pack_box(box)  # ABI 14:double[6](3 个边长或 3×3 约化盒向量都可)
            self.lib.call("kc_h2d", C.c_void_p(self.ptrs[roles["box"]]), b.ctypes.data, C.c_size_t(b.nbytes))

    def set_table(self, name, coeffs):
        """整表替换系数(ABI 15;下一次 launch 生效)。系数个数必须与计划相同。"""
        t = (self.region.get("tables") or {}).get(name)
        if t is None:
            raise KeyError(f"计划里没有表 {name!r}(有:{sorted(self.region.get('tables') or {})})")
        c = np.ascontiguousarray(coeffs, dtype=np.float64).ravel()
        if c.size != t["count"]:
            raise ValueError(f"表 {name!r} 要 {t['count']} 个系数,给了 {c.size}")
        self.lib.call("kc_h2d", C.c_void_p(self.ptrs[t["slot"]]), c.ctypes.data, C.c_size_t(c.nbytes))

    def launch(self):
        """在默认流上发射一遍(不同步)。"""
        self.lib.call("kc_exec_forces", self.arr, len(self.ptrs), self.launches, len(self.region["launches"]), None)

    def fetch(self):
        n = self.region["n_atoms"]
        roles = self.region["roles"]
        f = np.empty((n, 3), dtype=np.float64)
        e = np.empty(1, dtype=np.float64)
        self.lib.call("kc_d2h", f.ctypes.data, C.c_void_p(self.ptrs[roles["forces"]]), C.c_size_t(f.nbytes))
        self.lib.call("kc_d2h", e.ctypes.data, C.c_void_p(self.ptrs[roles["energy"]]), C.c_size_t(8))
        return f, float(e[0])

    def close(self):
        for p in self.owned:
            self.lib.raw("kc_free", C.c_void_p(p.value))
        self.owned = []


def run(lib, region, positions, box=None, tables=None):
    """在默认流上执行一次力区域计划(ctypes;测试与对照用),返回 (forces[N,3], energy)。
    tables:{表名: 系数}(ABI 15),先替换再发射;缺省用计划里的初值。"""
    pr = Prepared(lib, region)
    try:
        for nm, c in (tables or {}).items():
            pr.set_table(nm, c)
        pr.set_inputs(positions, box)
        pr.launch()
        lib.call("kc_sync")
        return pr.fetch()
    finally:
        pr.close()


def register_commit_check(module_path, tag=None):
    """把 libkernelcraft_module.so 的 molink_kc_check_device_error 登记为 MOLINK runtime 的提交前检查
    (molink.runtime.commit_checks;2026-12-09,同 molink.jaxmlp.force.register_overflow_check)。

    模块每步把 KERNELCRAFT 设备守卫标志(越界索引等失败输入)异步拷回,下一次力评估时报错;登记之后,SegmentRunner /
    `molink run` 在写输出和 checkpoint 之前还会同步检查一次,出错那一段不提交。同一路径的 .so 在进程里只装一次,这里
    ctypes 打开的就是 MOLINKForce 插件用的那一份。旧版模块(ABI 13 及以前)没有这个函数:只提示一次,照旧运行。"""
    import os

    from molink.runtime import commit_checks
    path = os.path.abspath(module_path)
    key = ("kernelcraft_device_error", path) + ((tag,) if tag else ())
    if key in commit_checks.registered():
        return
    lib = C.CDLL(path)
    fn = getattr(lib, "molink_kc_check_device_error", None)
    # 2026-12-16(P1.1):tag = 模块 config 里的 "tag";只查这个 tag 的实例,检查也只属于带这个 tag 的 Context
    ft = getattr(lib, "molink_kc_check_device_error_tag", None) if tag else None
    if ft is not None:
        ft.argtypes, ft.restype = [C.c_char_p, C.c_char_p, C.c_size_t], C.c_int
        tb = tag.encode()

        def check_tag():
            buf = C.create_string_buffer(1024)
            bad = ft(tb, buf, len(buf))
            if bad != 0:
                raise RuntimeError(f"kernelcraft module ({path}, tag {tag}): {buf.value.decode(errors='replace')}; the "
                                   "results since the last checkpoint are not committed")

        commit_checks.register(key, check_tag, scope=tag)
        return
    if fn is None:
        print(f"NOTE: {path} has no molink_kc_check_device_error (built before 2026-12-09): this module does not "
              "report KERNELCRAFT device errors at all", flush=True)
        commit_checks.register(key, lambda: None)
        return
    fn.argtypes, fn.restype = [C.c_char_p, C.c_size_t], C.c_int

    def check():
        buf = C.create_string_buffer(1024)
        bad = fn(buf, len(buf))
        if bad != 0:
            raise RuntimeError(f"kernelcraft module ({path}): {buf.value.decode(errors='replace')}; the results since "
                               "the last checkpoint are not committed")

    commit_checks.register(key, check)
