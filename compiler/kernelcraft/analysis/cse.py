"""共享项识别与计划报告(M-D 第二段 D3,docs/PLAN_2026-11-22_MD2_FOUNDATION.md;RFC §2 "Canonicalization /
Common subexpression detection"、§3.1 F2)。

本步只识别、只报告,不改计划:kernel 里真正共用计算放到第一个具体算子那一步做。

每个算子声明自己要用的"共享项"(注册表 shared_terms:"builtin" = 下面 BUILTIN 里的内建规则;可调用对象 =
register_operator 登记的 terms(params, ctx) → [(kind, key), …];None = 不声明)。kind 与键沿用 openmm-ES
CVGraph 计划报告(openmm-ES src/om_sampling/cvgraph/plan.py;design_cvgraph.md §2.4)的口径,方便对拍:
  point        (原子组 tuple, 中心类型, pbc)          单原子:((i,), "atom", False)          ↔ openmm-ES points
  pair         (min(i,j), max(i,j), pbc)              同一对原子的距离                        ↔ openmm-ES pairs
  pair_switch  (min, max, pbc, 开关函数参数…)          同一对、同一开关函数的取值               ↔ openmm-ES molink_shared 的 pair switch
  msd          (原子组 tuple, pbc, 类型, 参照, …)       同一组对同一参照的 MSD 条目              ↔ openmm-ES msd_entries
  torsion      (4 原子 tuple, pbc)                   同一个二面角 φ(φ / cos φ / sin φ 共用)      ↔ openmm-ES 的 trig 参数 CV
键是语义参数本身(tuple),不用 hash(项目规则)。

report(ir, pbc, base_dir) → {"kinds": {kind: {"requested", "unique"}}, "duplicated": bool,
                             "shared": {kind: {"keys": 被 ≥ 2 次请求的键数, "examples": 前若干个 {key, users}}},
                             "deps": {算子名: {kind: 请求数}}}
确定性:全部排序输出(I5)。
"""
from __future__ import annotations

from ..api import operators_registry as reg

EXAMPLES = 8  # 每类最多列几个被共享的键(报告大小有界;总数在 "keys")


def _table(t, base_dir):
    from ..runtime.executor import _table as tab  # 同一份索引表读取逻辑
    return [int(v) for v in tab(t, base_dir)]


def _pair(i, j, pbc):
    return (min(i, j), max(i, j), bool(pbc))


def _terms_distance(p, ctx):
    i, j = int(p["i"]), int(p["j"])
    return [("point", ((i,), "atom", False)), ("point", ((j,), "atom", False)),
            ("pair", _pair(i, j, ctx["pbc"]))]


def _terms_contact(p, ctx):
    a, b = _table(p["group_a"], ctx["base_dir"]), _table(p["group_b"], ctx["base_dir"])
    out = []
    for i in a:
        for j in b:
            if i == j:  # 自对跳过(oracle 与 kernel 的约定)
                continue
            pr = _pair(i, j, ctx["pbc"])
            out.append(("pair", pr))
            out.append(("pair_switch", pr + (float(p["r0"]), int(p["p"]))))
    return out


def _terms_torsion(p, ctx):
    """二面角:4 个原子点 + 一个二面角项(atoms, pbc)。cos / sin 只是对同一个 φ 的后处理,所以 φ、cos φ、sin φ
    三个算子共用同一个二面角项(PTP1B C2:6 个主链二面角各被 3 个算子请求)。键用原子顺序本身(反向的 4 元组
    φ 相同,也规范到较小的那个方向)。"""
    a = tuple(_table(p["atoms"], ctx["base_dir"]))
    key = min(a, tuple(reversed(a)))
    return [("point", ((i,), "atom", False)) for i in a] + [("torsion", (key, bool(ctx["pbc"])))]


def _terms_rmsd(p, ctx):
    g = tuple(_table(p["group"], ctx["base_dir"]))
    ref = p["ref_file"] if isinstance(p["ref_file"], str) else "inline"
    # rmsd_observer 不做 PBC 展开(oracle 约定);类型 optimal(Kabsch)
    return [("msd", (g, False, "optimal", ref))]


BUILTIN = {"cv_distance_bias": _terms_distance, "cv_contact_bias": _terms_contact,
           "rmsd_observer": _terms_rmsd, "cv_torsion_bias": _terms_torsion}


_CVG_NODE_TERM = {"torsion": "torsion", "distance": "pair"}


def _terms_cv_family(op, ctx):
    """2026-12-16(P2.1):cv_bias / cv_table_bias / cv_rmsd_bias 的共享项 = 它们的 CV 节点(lowering/templates.cv_nodes_of,
    与 kc_tpl_cv_group 去重用的是同一个键)。二面角、距离节点按 torsion / pair 记(与 cv_torsion_bias、cv_distance_bias
    的键同口径,跨族的重复也能看到);其余记 cv_node。读不到参照 / 帧文件时不报。"""
    from ..lowering import templates as tpl
    try:
        nodes = tpl.cv_nodes_of(op["type"], op["params"], ctx["base_dir"])
    except (OSError, ValueError, KeyError):
        return []
    out = []
    for key, kind, a, _ex, _o in nodes:
        if kind == "torsion":
            out.append(("torsion", (key[1], bool(ctx["pbc"]))))
        elif kind == "distance":
            out.append(("pair", _pair(a[0], a[1], ctx["pbc"])))
        else:
            out.append(("cv_node", key))
    return out


def terms_of(op, ctx):
    st = reg.OPERATORS[op["type"]].get("shared_terms")
    if st is None and op["type"] in ("cv_bias", "cv_table_bias", "cv_rmsd_bias", "cv_torsion_table_bias"):
        return [(str(k), tuple(key)) for k, key in _terms_cv_family(op, ctx)]
    if st is None:
        return []
    fn = BUILTIN[op["type"]] if st == "builtin" else st
    return [(str(k), tuple(key)) for k, key in fn(op["params"], ctx)]


def _jsonable(key):
    return [(_jsonable(x) if isinstance(x, tuple) else (f"<{len(x)} bytes>" if isinstance(x, bytes) else x)) for x in key]


def report(ir, pbc, base_dir=None, types=None):
    """types:只统计这些 type 的算子(力区域计划传力块 type,observer 不在计划里);None = 全部用户算子。"""
    ctx = {"pbc": bool(pbc), "base_dir": base_dir}
    pos = {oid: i for i, oid in enumerate(ir["topo_order"])}
    users = {}   # (kind, key) → [算子名…](按拓扑序,重复请求重复记)
    deps = {}
    ops = [o for o in ir["operators"] if not o["elaborated"] and (types is None or o["type"] in types)]
    for op in sorted(ops, key=lambda o: pos[o["id"]]):
        ts = terms_of(op, ctx)
        if not ts:
            continue
        cnt = {}
        for kind, key in ts:
            users.setdefault((kind, key), []).append(op["name"])
            cnt[kind] = cnt.get(kind, 0) + 1
        deps[op["name"]] = dict(sorted(cnt.items()))
    kinds, shared = {}, {}
    for (kind, key), us in users.items():
        k = kinds.setdefault(kind, {"requested": 0, "unique": 0})
        k["requested"] += len(us)
        k["unique"] += 1
        if len(us) > 1:
            shared.setdefault(kind, []).append((key, us))
    out_shared = {}
    for kind in sorted(shared):
        items = sorted(shared[kind], key=lambda kv: (repr(kv[0])))
        out_shared[kind] = {"keys": len(items),
                            "examples": [{"key": _jsonable(k), "users": sorted(set(us)),
                                          "requests": len(us)} for k, us in items[:EXAMPLES]]}
    kinds = dict(sorted(kinds.items()))
    return {"kinds": kinds, "duplicated": any(v["requested"] > v["unique"] for v in kinds.values()),
            "shared": out_shared, "deps": dict(sorted(deps.items()))}
