"""V1-2 融合候选生成 + 合法性(RFC §3;docs/KERNELCRAFT_V1_PLAN_DRAFT.md §4 V1-2)。

输入:过 Verifier 的 StepIR(analysis/build.py)。输出:融合计划
  {"accepted": [组], "not_lowerable": [组], "rejected": [{组, diagnostics}]}
组 = {"id": "fg-NNN", "kind": "batch"|"chain", "members": [op id…], "types": [...], "lowering": 符号|None}

两类候选(RFC §3.1):
- batch(水平,F2/F3):同一 type、彼此无依赖路径的算子(如 32 个 CV 一起累加 forces@t+1)。
- chain(纵向,F1/F4):逐元素算子沿 RAW 边首尾相接(VV kick → drift)。

合法性规则(每条都有负向测试,D-7;诊断码 KC-F00x,ref = 规则号):
- FL-1 PHYSICAL 次序:chain 组内任两成员间不得有 PHYSICAL 边(清零→累加、force_boundary 是
  物理次序,不能并进同一 kernel 的逐元素流水);batch 组成员间不得有任何边(相互独立才能并行合并)。
- FL-2 全局归约边界:domain 为 Global 的算子(rmsd_observer、energy_reduce、kinetic_energy、
  force_zero)与需要全局中间量的算子(cv_contact_bias:先求 C 再施力)不得进 chain;
  batch 只允许注册表 fusion.batch 为真的 type(内部分段已由模板处理)。RFC §2.1:"把依赖全局 RMSD 的
  CV 当作纯 per-particle kernel"属非法。
- FL-3 无环:把组收缩为一个节点后依赖图仍须是 DAG(组外节点不得夹在两个成员之间)。
- FL-5 黑盒边界(D2,RFC §1.2):未声明效应的算子(注册表 effects = ("Opaque",))是同步边界——不进任何组,
  组成员在拓扑序上不得分处它的两侧(否则合并后的发射会越过它)。候选生成时就在黑盒处切开;FL-5 兜底。
- FL-4 用户约束(RFC V1 `no_fuse/no_reorder/deterministic`):成员在 no_fuse 内 → 拒;
  no_reorder 时 batch 成员须在 topo 全序中连续;deterministic 时拒绝合并多个 atomic_add 写者
  (合并会改变力的累加次序;V0 只承诺 run_to_run,02 §5.5)。

lowering(V1-1):合法组查 lowering.templates.lookup;未命中 → not_lowerable(执行时回退 B1 unfused)。
确定性:候选按 topo 序生成,组号按生成序,输出可字节级复现(I5)。约束暂由 API 传入,
spec schema v0 无对应字段(V1 schema 升级时再加,见计划)。
"""
from __future__ import annotations

from ..api import operators_registry as reg
from ..api.diagnostics import d, sorted_unique
from ..lowering import templates as tpl

# 三个类型集合由注册表的 fusion 字段派生(D1,docs/PLAN_2026-11-22_MD2_FOUNDATION.md);
# 模块属性 FUSIBLE_BATCH_TYPES / ELEMENTWISE_TYPES / GLOBAL_BOUNDARY_TYPES 每次访问现算(PEP 562),
# register_operator 之后立即生效。
_DERIVED = {"FUSIBLE_BATCH_TYPES": reg.batch_types, "ELEMENTWISE_TYPES": reg.elementwise_types,
            "GLOBAL_BOUNDARY_TYPES": reg.global_boundary_types}


def __getattr__(name):
    if name in _DERIVED:
        return _DERIVED[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

CODES = {"FL-1": "KC-F001", "FL-2": "KC-F002", "FL-3": "KC-F003", "FL-4": "KC-F004", "FL-5": "KC-F005"}


def _opaque_positions(ir, pos):
    """黑盒算子在拓扑序中的位置(升序)。"""
    return sorted(pos[o["id"]] for o in ir["operators"] if reg.is_opaque(o["type"]))


def _ctx(ir):
    ops = {o["id"]: o for o in ir["operators"]}
    pos = {oid: i for i, oid in enumerate(ir["topo_order"])}
    succ = {oid: set() for oid in ops}
    for e in ir["edges"]:
        succ[e["src"]].add(e["dst"])
    return ops, pos, succ


def _diag(rule, members, msg):
    return d(CODES[rule], f"/fusion/{'+'.join(members)}", msg, ref=rule)


def check_group(ir, kind, members, constraints=None):
    """对一个候选组跑 FL-1…FL-4,返回诊断列表(空 = 合法)。"""
    cons = constraints or {}
    ops, pos, succ = _ctx(ir)
    members = sorted(members, key=pos.__getitem__)
    mset = set(members)
    types = [ops[m]["type"] for m in members]
    out = []
    # FL-1
    for e in ir["edges"]:
        if e["src"] in mset and e["dst"] in mset:
            if kind in ("batch", "cvgroup"):
                out.append(_diag("FL-1", members, f"{kind} 成员间有 {e['type']} 边 "
                                 f"{e['src']}→{e['dst']}({e['instance']}),不独立"))
            elif e["type"] == "PHYSICAL":
                out.append(_diag("FL-1", members, f"chain 跨 PHYSICAL 边 {e['src']}→{e['dst']}"
                                 f"({e['marker'] or '清零次序'})"))
    # FL-2
    if kind == "chain":
        gb, ew = reg.global_boundary_types(), reg.elementwise_types()
        for m, t in zip(members, types):
            if t in gb or t not in ew:
                out.append(_diag("FL-2", members, f"{m}({t})不是逐元素算子或是全局归约边界,"
                                 "不能进 chain"))
    elif kind == "cvgroup":  # 2026-12-16(P2.1):单 block CV 偏置一族 + 二面角模板偏置,可混合 type(模板内部处理全局量)
        bad = sorted({t for t in types if t not in tpl.CVGROUP_TYPES})
        if bad:
            out.append(_diag("FL-2", members, f"cvgroup 只允许 type ∈ {sorted(tpl.CVGROUP_TYPES)},实际含 {bad}"))
    else:
        bt_ = reg.batch_types()
        if len(set(types)) != 1 or types[0] not in bt_:
            out.append(_diag("FL-2", members, f"batch 只允许单一 type ∈ {sorted(bt_)},"
                             f"实际 {sorted(set(types))}"))
    # FL-3:收缩后无环 ⇔ 不存在 成员 → 组外 → … → 成员 的路径
    for m in members:
        stack, seen = [x for x in succ[m] if x not in mset], set()
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            for y in succ[x]:
                if y in mset:
                    out.append(_diag("FL-3", members, f"组外节点 {x} 夹在成员 {m} 与 {y} 之间,"
                                     "收缩后成环"))
                elif y not in seen:
                    stack.append(y)
    # FL-5
    for m in members:
        if reg.is_opaque(ops[m]["type"]):
            out.append(_diag("FL-5", members, f"{m}({ops[m]['type']})未声明效应(黑盒),不能进融合组"))
    lo, hi = pos[members[0]], pos[members[-1]]
    for p in _opaque_positions(ir, pos):
        if lo < p < hi:
            oid = ir["topo_order"][p]
            out.append(_diag("FL-5", members, f"组成员分处黑盒算子 {oid}({ops[oid]['type']})两侧,"
                             "合并会让发射越过同步边界"))
    # FL-4
    nf = set(cons.get("no_fuse", ()))
    for m in members:
        if ops[m]["name"] in nf:
            out.append(_diag("FL-4", members, f"{m}({ops[m]['name']})在 no_fuse 约束内"))
    if cons.get("no_reorder") and kind in ("batch", "cvgroup"):
        ps = [pos[m] for m in members]
        if ps != list(range(ps[0], ps[0] + len(ps))):
            out.append(_diag("FL-4", members, "no_reorder:batch 成员在 topo 全序中不连续,合并会改发射次序"))
    if cons.get("deterministic"):
        adders = [m for m in members
                  if any(v["mode"] == "atomic_add" for v in ops[m]["outputs"])]
        if len(adders) > 1:
            out.append(_diag("FL-4", members, f"deterministic:合并 {len(adders)} 个 atomic_add 写者"
                             "会改变力的累加次序"))
    return sorted_unique(out)


def _cvgroup_candidates(ir, base_dir=None, refs=None):
    """cvgroup 候选(2026-12-16,P2.1):单 block CV 偏置一族(cv_bias / cv_table_bias / cv_rmsd_bias / cv_torsion_table_bias)按黑盒位置分段,
    每段一个候选;系数表超过 4 张时按出现顺序切开。二面角模板偏置 cv_torsion_bias 不在这里(它默认走 torsion batch);
    与段内节点共用二面角的 cv_torsion_bias 记进候选的 "join"(由 cost.select 决定是否并入,P2.3)。
    只有一个成员、且成员内部没有重复节点时不成候选(没有可共享的计算,也不省发射)。"""
    ops, pos, _succ = _ctx(ir)
    fam = [t for t in tpl.CVGROUP_TYPES if t != "cv_torsion_bias"]
    ids = [oid for oid in ir["topo_order"] if ops[oid]["type"] in fam]
    if not ids:
        return []
    cuts = _opaque_positions(ir, pos)
    segs, cur = [], [ids[0]]
    for oid in ids[1:]:
        if any(pos[cur[-1]] < c < pos[oid] for c in cuts):
            segs.append(cur)
            cur = [oid]
        else:
            cur.append(oid)
    segs.append(cur)
    out = []
    for seg in segs:  # 系数表 ≤ 4 张
        parts, cur, tabs = [], [], []
        for oid in seg:
            p = ops[oid]["params"]
            nt = [p["table"]] if ops[oid]["type"] in tpl.TABLE_TYPES and p["table"] not in tabs else []
            if len(tabs) + len(nt) > tpl.CVGROUP_MAX_TABLES:
                parts.append(cur)
                cur, tabs = [], []
                nt = [p["table"]] if ops[oid]["type"] in tpl.TABLE_TYPES else []
            cur.append(oid)
            tabs += nt
        parts.append(cur)
        for mem in parts:
            types = [ops[m]["type"] for m in mem]
            prm = [ops[m]["params"] for m in mem]
            rl = [(refs or {}).get(ops[m]["name"]) for m in mem]
            try:
                req, uniq, _s, _g = tpl.cv_group_stats(types, prm, base_dir, rl)
            except (OSError, ValueError, KeyError):
                continue  # 读不到参照 / 帧文件等:不成候选(照旧单独发射,由执行器报真正的错)
            keys = set()
            for t, p, r in zip(types, prm, rl):
                keys |= {k for k, *_ in tpl.cv_nodes_of(t, p, base_dir, r)}
            join = [oid for oid in ir["topo_order"] if ops[oid]["type"] == "cv_torsion_bias"
                    and tpl.cv_nodes_of("cv_torsion_bias", ops[oid]["params"], base_dir)[0][0] in keys]
            if len(mem) < 2 and req == uniq and not join:
                continue
            out.append((mem, join))
    return out


def _candidates(ir):
    ops, pos, succ = _ctx(ir)
    order = ir["topo_order"]
    cands = []
    by_type = {}
    batch, ew = reg.batch_types(), reg.elementwise_types()
    for oid in order:
        t = ops[oid]["type"]
        if t in batch:
            by_type.setdefault(t, []).append(oid)
    # 黑盒处切开:同一 type 的实例按黑盒位置分段,每段各成一个候选(D2;没有黑盒时与 D1 前相同)
    cuts = _opaque_positions(ir, pos)
    segs = []
    for t, ids in by_type.items():
        cur = [ids[0]]
        for oid in ids[1:]:
            if any(pos[cur[-1]] < c < pos[oid] for c in cuts):
                segs.append(cur)
                cur = [oid]
            else:
                cur.append(oid)
        segs.append(cur)
    for seg in sorted(segs, key=lambda g: pos[g[0]]):
        if len(seg) > 1:
            cands.append(("batch", seg))
    # chain:沿 topo 序找逐元素算子的 RAW 首尾相接(生产者唯一后继为本链下一个)
    used = set()
    raw = {(e["src"], e["dst"]) for e in ir["edges"] if e["type"] == "RAW"}
    for oid in order:
        if oid in used or ops[oid]["type"] not in ew:
            continue
        chain = [oid]
        while True:
            nxt = [y for y in order[pos[chain[-1]] + 1:]
                   if (chain[-1], y) in raw and ops[y]["type"] in ew]
            if not nxt or nxt[0] in used:
                break
            chain.append(nxt[0])
        if len(chain) > 1:
            cands.append(("chain", chain))
            used.update(chain)
    return cands


def _lowering(kind, types):
    if kind == "cvgroup":
        return "kc_tpl_cv_group"
    return tpl.lookup(kind, types[0] if kind == "batch" else tuple(types))


def propose(ir, constraints=None, cvgroup=False, base_dir=None, refs=None):
    """cvgroup(2026-12-16,P2.1):True 时另外生成 cvgroup 候选(通用 CSE,lowering kc_tpl_cv_group);缺省 False,
    计划与之前逐字节相同。"""
    ops, pos, _succ = _ctx(ir)
    plan = {"accepted": [], "not_lowerable": [], "rejected": []}
    cands = list(_candidates(ir))
    joins = {}
    if cvgroup:
        for mem, join in _cvgroup_candidates(ir, base_dir, refs):
            joins[len(cands)] = join
            cands.append(("cvgroup", mem))
    for k, (kind, members) in enumerate(cands):
        members = sorted(members, key=pos.__getitem__)
        types = [ops[m]["type"] for m in members]
        g = {"id": f"fg-{k:03d}", "kind": kind, "members": members, "types": types}
        diags = check_group(ir, kind, members, constraints)
        if diags:
            plan["rejected"].append({**g, "diagnostics": [x.to_dict() for x in diags]})
            continue
        sym = _lowering(kind, types)
        # chain 只取能实例化的最长前缀(V1-1 有 kick+drift;vv_v_half2 不在链实例里)
        if sym is None and kind == "chain":
            for cut in range(len(members) - 1, 1, -1):
                s2 = _lowering(kind, types[:cut])
                if s2 and not check_group(ir, kind, members[:cut], constraints):
                    g = {**g, "members": members[:cut], "types": types[:cut]}  # 子集重新过 FL-1…4
                    sym = s2
                    break
        g["lowering"] = sym
        if kind == "cvgroup" and joins.get(k):
            g["join"] = joins[k]
        (plan["accepted"] if sym else plan["not_lowerable"]).append(g)
    opq = [{"id": oid, "name": ops[oid]["name"], "type": ops[oid]["type"],
            "reason": "未声明效应(黑盒,RFC §1.2):同步边界,没有参与融合,单独发射"}
           for oid in ir["topo_order"] if reg.is_opaque(ops[oid]["type"])]
    if opq:  # 没有黑盒时计划结构与 D1 前逐字节相同
        plan["opaque"] = opq
    return plan


def condensed_order(ir, groups):
    """组收缩后的拓扑序(V1-3 执行器发射序):节点 = 组号或未融合的 op id;
    边 = IR 边投影到节点(组内边去掉);Kahn,tie-break = 节点在 IR topo 序中首次出现的位置。
    FL-3 已保证无环;仍有环则 raise(内部 bug)。"""
    import heapq
    node_of = {m: g["id"] for g in groups for m in g["members"]}
    first = {}
    for i, oid in enumerate(ir["topo_order"]):
        first.setdefault(node_of.get(oid, oid), i)
    succ = {n: set() for n in first}
    indeg = {n: 0 for n in first}
    for e in ir["edges"]:
        a, b = node_of.get(e["src"], e["src"]), node_of.get(e["dst"], e["dst"])
        if a != b and b not in succ[a]:
            succ[a].add(b)
            indeg[b] += 1
    heap = [(first[n], n) for n, d in indeg.items() if d == 0]
    heapq.heapify(heap)
    order = []
    while heap:
        _p, n = heapq.heappop(heap)
        order.append(n)
        for m in sorted(succ[n]):
            indeg[m] -= 1
            if indeg[m] == 0:
                heapq.heappush(heap, (first[m], m))
    if len(order) != len(first):
        raise ValueError(f"组收缩后成环:{sorted(set(first) - set(order))}(FL-3 应已拦住)")
    return order
