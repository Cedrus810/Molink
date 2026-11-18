"""Verifier 规则书实现(02 §4 索引 + §4.1 逐条细则;批次 2)。

原则:
- **Verifier 是信任锚**:一切判定从 ir["operators"]/["buffers"]/["edges"]
  重算,不信任各 pass 的预计算产物(它们服务 dump 与消费方)。
- 诊断对象统一(api.diagnostics.Diagnostic):code=KC-Exxx;pointer=IR 路径
  (/operators/{id} 或 /buffers/{name});message 含实例/节点与原因;ref=规则号
  (02 §4:违规节点 id、相关 buffer 与 epoch、违反的规则号)。
- D-7:每条规则有负向测试(tests/verifier/defect_injection.py 的
  NT-01…NT-09)证明其会报错;没有负向测试的规则视为未实现。

规则函数签名统一 (ir, ctx) -> [Diagnostic];ctx 由 verify() 一次性构建。
"""
from __future__ import annotations

from ...api import operators_registry as reg
from ...api.diagnostics import d, sorted_unique
from .. import dag as _dag
from ...ir import buffers as bufs
from ...ir.step_ir import carried_in_instances

# R-08 单位允许集(V0 全部 BufferSpec 单位;02 §5)
_UNITS_LEGAL = frozenset({"nm", "nm/ps", "kJ/mol/nm", "kJ/mol",
                          "dimensionless"})  # 配位数 record(2026-11-13 验收 D6)

# R-07 合法写者策略模式(02 §3 三种合法情形 + 平写;mode 派生)
_MODE2POL = {"atomic_add": "atomic", "reduce": "split_reduce",
             "zero": "zero", "write": "overwrite"}
_LEGAL_POLICY_SETS = (
    frozenset({"atomic"}),
    frozenset({"zero", "atomic"}),      # zero_then_sum(02 §3)
    frozenset({"split_reduce"}),
    frozenset({"overwrite"}),
    frozenset({"zero"}),
)


def _topo_pos(ir):
    """topo 序位;stored topo 不覆盖全节点时重算(注入后的保险)。"""
    order = ir.get("topo_order") or []
    ids = {op["id"] for op in ir["operators"]}
    if order and set(order) == ids and len(order) == len(ids):
        return {oid: i for i, oid in enumerate(order)}
    order = _dag.kahn(ir["operators"], ir["edges"])
    return {oid: i for i, oid in enumerate(order)}


def _build_ctx(ir):
    ctx = {
        "ops": ir["operators"],
        "ops_by_id": {op["id"]: op for op in ir["operators"]},
        "buffer_by_name": {b["name"]: b for b in ir["buffers"]},
        "producers": {},   # inst → [op id](sorted)
        "readers": {},     # inst → [op id](sorted)
        "writers": {},     # inst → {mode: [op id]}
    }
    ctx["topo_pos"] = _topo_pos(ir)
    for op in ir["operators"]:
        for v in op["inputs"]:
            ctx["readers"].setdefault(v["instance"], []).append(op["id"])
        for v in op["outputs"]:
            ctx["writers"].setdefault(v["instance"], {}) \
                         .setdefault(v["mode"], []).append(op["id"])
            ctx["producers"].setdefault(v["instance"], []).append(op["id"])
    for m in ctx["producers"].values():
        m.sort()
    for m in ctx["readers"].values():
        m.sort()
    return ctx


# ---------------------------------------------------------------------------
# R-01…R-09(02 §4.1)
# ---------------------------------------------------------------------------

def r01_undefined_read(ir, ctx):
    """R-01:任何读的实例必须有产生写,或属携带输入合法集(05 §2)。"""
    out = []
    legal = carried_in_instances()
    for inst in sorted(ctx["readers"]):
        if inst in legal or ctx["producers"].get(inst):
            continue
        for rid in ctx["readers"][inst]:
            out.append(d("KC-E001", f"/operators/{rid}",
                         f"读 {inst} 无产生写,且不属携带输入合法集 "
                         f"{sorted(legal)}", ref="R-01"))
    return out


EPOCHS_SHARE_STORAGE = "epochs_share_storage"


def _r02_intervals(ir, ctx, name):
    """buffer name 各 epoch 实例在 step 全序上的存活区间(从 ops 重算,不用 liveness pass 产物)。
    -1 = step 开始;END = len(全序) = step 末。携带输入从 -1 起;@t+1 状态(携带输出)到 END。"""
    end = len(ctx["topo_pos"])
    carried = carried_in_instances()
    iv = {}
    insts = sorted({v["instance"] for op in ir["operators"] for v in op["inputs"] + op["outputs"]
                    if bufs.split_instance(v["instance"])[0] == name} |
                   {i for i in carried if bufs.split_instance(i)[0] == name})
    persistent = ctx["buffer_by_name"][name]["lifetime_class"] == bufs.LIFETIME_PERSISTENT
    for inst in insts:
        pos = [ctx["topo_pos"][o] for o in ctx["producers"].get(inst, [])] + \
              [ctx["topo_pos"][o] for o in ctx["readers"].get(inst, [])]
        lo = -1 if inst in carried else (min(pos) if pos else end)
        hi = max(pos) if pos else lo
        if persistent and inst.endswith("@t+1"):
            hi = end
        iv[inst] = (lo, hi)
    return iv


def r02_illegal_alias(ir, ctx):
    """R-02(V1-5 liveness 版):buffer 声明 alias_policy="epochs_share_storage"(各 epoch 实例共用一块存储)
    时,任两个实例的存活区间(闭区间,同一节点读旧写新也算相交——不允许原地覆盖)不得相交;
    其他非空同址声明一律拒(未知语义不静默接受)。执行层 arena 的同类复核见 lowering/memory.verify。"""
    out = []
    for b in ir["buffers"]:
        pol = b["alias_policy"]
        if pol is None:
            continue
        if pol != EPOCHS_SHARE_STORAGE:
            out.append(d("KC-E002", f"/buffers/{b['name']}",
                         f"buffer {b['name']} 携带未知同址声明 alias_policy={pol!r}"
                         f"(只认 {EPOCHS_SHARE_STORAGE!r})", ref="R-02"))
            continue
        iv = _r02_intervals(ir, ctx, b["name"])
        names = sorted(iv)
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                (a0, a1), (b0, b1) = iv[x], iv[y]
                if a0 <= b1 and b0 <= a1:
                    out.append(d("KC-E002", f"/buffers/{b['name']}",
                                 f"{x} 存活 [{a0},{a1}] 与 {y} 存活 [{b0},{b1}] 相交,"
                                 f"不能共用存储(旧版仍被读时被覆盖)", ref="R-02"))
    return out


def r03_force_not_zeroed(ir, ctx):
    """R-03:被 atomic_add 写的实例必须先有 Zero,且 Zero 在全部累积之前。"""
    out = []
    for inst in sorted(ctx["writers"]):
        adds = ctx["writers"][inst].get("atomic_add")
        if not adds:
            continue
        zeros = ctx["writers"][inst].get("zero")
        if not zeros:
            name, _ep = bufs.split_instance(inst)
            out.append(d("KC-E003", f"/buffers/{name}",
                         f"实例 {inst} 被 atomic_add 写入(写者 {adds})"
                         "但无 Zero 节点", ref="R-03"))
            continue
        zpos = min(ctx["topo_pos"][z] for z in zeros)
        for aid in adds:
            if ctx["topo_pos"][aid] < zpos:
                out.append(d("KC-E003", f"/operators/{aid}",
                             f"atomic_add {aid} 排在 Zero(位置 "
                             f"{zpos})之前:实例 {inst} 清零次序非法", ref="R-03"))
    return out


def r04_cycle(ir, ctx):
    """R-04:L2 依赖图必须是 DAG(含 PHYSICAL 边,02 §4)。"""
    ids = {op["id"] for op in ir["operators"]}
    indeg = {i: 0 for i in ids}
    succ = {i: [] for i in ids}
    for e in ir["edges"]:
        if e["src"] in ids and e["dst"] in ids:  # 悬挂边不参与(另有规则域)
            succ[e["src"]].append(e["dst"])
            indeg[e["dst"]] += 1
    stack = [i for i, dg in indeg.items() if dg == 0]
    seen = 0
    while stack:
        i = stack.pop()
        seen += 1
        for j in succ[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                stack.append(j)
    if seen == len(ids):
        return []
    leftover = sorted(i for i, dg in indeg.items() if dg > 0)
    return [d("KC-E004", "/edges",
              f"依赖环:Kahn 残余节点 {leftover}(PHYSICAL 边同样生效)",
              ref="R-04")]


def r05_inplace_alias(ir, ctx):
    """R-05:节点输入输出同实例且非 elementwise 同映射 → 拒(V0 无此情形)。"""
    out = []
    for op in ir["operators"]:
        in_insts = {v["instance"] for v in op["inputs"]}
        out_insts = {v["instance"] for v in op["outputs"]}
        overlap = sorted(in_insts & out_insts)
        if overlap:
            out.append(d("KC-E005", f"/operators/{op['id']}",
                         f"输入输出同址 {overlap}(V0 注册表无 elementwise"
                         "同映射,一律拒)", ref="R-05"))
    return out


def r06_stale_force_reuse(ir, ctx):
    """R-06:力块移位等价式(02 §4.1;携带输入 forces@t 的产生模板)。"""
    out = []
    f_new = bufs.instance("forces", "t+1")
    x_new = bufs.instance("positions", "t+1")
    x_old = bufs.instance("positions", "t")
    adds = ctx["writers"].get(f_new, {}).get("atomic_add", [])
    if not adds:
        return out  # 无力块:累积问题归 R-03,此处无链可查
    for aid in adds:
        in_insts = {v["instance"] for v in ctx["ops_by_id"][aid]["inputs"]}
        if x_new not in in_insts:
            out.append(d("KC-E006", f"/operators/{aid}",
                         f"力块写者 {aid} 未读 {x_new}(坐标落位断裂)",
                         ref="R-06"))
        if x_old in in_insts:
            out.append(d("KC-E006", f"/operators/{aid}",
                         f"力块写者 {aid} 读 {x_old}:复用上一 step 的力而"
                         "坐标已更新", ref="R-06"))
    overs = ctx["writers"].get(x_new, {}).get("write", [])
    if not overs:
        out.append(d("KC-E006", "/buffers/positions",
                     f"{x_new} 无 overwrite 产生者:携带输入 forces@t 的"
                     "产生模板缺失", ref="R-06"))
    # ③ 失效节点:V0 无参数/盒变更算子(字段位预留,guards),出现即拒(V2)
    return out


def r07_policy_confusion(ir, ctx):
    """R-07:写者策略集合必须落入合法模式;split_reduce scratch 不得被他人读。"""
    out = []
    for inst in sorted(ctx["writers"]):
        pols = {_MODE2POL[m] for m in ctx["writers"][inst]}
        if not any(pols <= legal for legal in _LEGAL_POLICY_SETS):
            name, _ep = bufs.split_instance(inst)
            out.append(d("KC-E007", f"/buffers/{name}",
                         f"实例 {inst} 累积策略混用 {sorted(pols)}(合法:"
                         "atomic / zero+atomic / split_reduce / overwrite / zero)",
                         ref="R-07"))
        if "split_reduce" in pols:
            for rid in ctx["readers"].get(inst, []):
                if ctx["ops_by_id"][rid]["type"] != "energy_reduce":
                    out.append(d("KC-E007", f"/operators/{rid}",
                                 f"split_reduce scratch {inst} 被非边界归约"
                                 f"算子 {rid} 读", ref="R-07"))
    return out


def r08_unit_precision(ir, ctx):
    """R-08:BufferSpec dtype/单位必须与 L0 contract 一致(02 §5)。"""
    out = []
    for b in ir["buffers"]:
        ptr = f"/buffers/{b['name']}"
        if b["dtype"] != "float64":
            out.append(d("KC-E008", ptr,
                         f"执行轨道 dtype 应为 float64,实际 {b['dtype']!r}"
                         "(02 §5.1)", ref="R-08"))
        if b["unit"] not in _UNITS_LEGAL:
            out.append(d("KC-E008", ptr,
                         f"单位 {b['unit']!r} 不在允许集 {sorted(_UNITS_LEGAL)}"
                         "(02 §5:绝不混用)", ref="R-08"))
    return out


def r09_observer_overreach(ir, ctx):
    """R-09:observer 只读不写力/状态;读实例的产生者必须在其调度序位之前。"""
    out = []
    allowed_eff = {"Read", "Reduce"}
    for op in ir["operators"]:
        if op["kind"] != reg.KIND_OBSERVER:
            continue
        ptr = f"/operators/{op['id']}"
        bad_eff = sorted(set(op["effects"]) - allowed_eff)
        if bad_eff:
            out.append(d("KC-E009", ptr,
                         f"observer {op['id']} 效应越权:{bad_eff}"
                         "(契约 v0.2 §3.2:observer 从不写回)", ref="R-09"))
        for v in op["outputs"]:
            name, _ep = bufs.split_instance(v["instance"])
            b = ctx["buffer_by_name"].get(name)
            ok = (b is not None
                  and b["lifetime_class"] == bufs.LIFETIME_HOST_VISIBLE
                  and v["mode"] == "write"
                  and (b["owner"] == f"operator:{op['name']}"
                       or (op["type"] in ("energy_reduce", "kinetic_energy")
                           and b["owner"] == "runtime")))
            if not ok:
                out.append(d("KC-E009", ptr,
                             f"observer {op['id']} 输出 {v['instance']} 非自身"
                             f"record buffer(mode={v['mode']!r})", ref="R-09"))
        opos = ctx["topo_pos"][op["id"]]
        for v in op["inputs"]:
            for pid in ctx["producers"].get(v["instance"], []):
                if ctx["topo_pos"][pid] > opos:
                    out.append(d("KC-E009", ptr,
                                 f"observer {op['id']} 读 {v['instance']},但产生者"
                                 f" {pid} 排在其后(调度边界越权)", ref="R-09"))
    return out


_RULES = (
    r01_undefined_read,
    r02_illegal_alias,
    r03_force_not_zeroed,
    r04_cycle,
    r05_inplace_alias,
    r06_stale_force_reuse,
    r07_policy_confusion,
    r08_unit_precision,
    r09_observer_overreach,
)


def verify(ir):
    """运行 R-01…R-09,返回统一诊断列表(确定性排序)。"""
    ctx = _build_ctx(ir)
    out = []
    for fn in _RULES:
        out += fn(ir, ctx)
    return sorted_unique(out)
