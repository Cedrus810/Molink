"""V1-5 Memory planner:liveness → arena 偏移分配 + 独立复核(RFC §4;docs/KERNELCRAFT_V1_PLAN_DRAFT.md §4 V1-5)。

工作对象是**实际发射表**(runtime.executor.Plan 的 boot / step 表,融合之后),不是 IR:融合后一条发射同时读写
多个 buffer,liveness 以发射为单位才对。分配单位是"父槽"(不是视图的槽;视图跟着父槽走)。

存活区间(单 stream、全序发射,happens-before = 发射序,RFC §4.2 冲突 1):
- step 阶段坐标 0..L-1(发射序),哨兵 -1 = step 开始、L = step 末(同步后 record D2H、槽对换)。
- boot 阶段坐标 0..B-1,哨兵 -1 = 上传完成、B = 交给 step 0。
- 事件:每条发射对每个父槽产生 def(整块覆盖写)或 use(读、atomic 累加、经视图的部分写)。scratch 槽
  在同一条发射内先写后读,记为该位置的 def。
- 区间起点:step 内首个事件是 use(读到上一步留下的值)或是携带输入(@t 状态)→ 从 -1 起;否则从首个 def 起。
- 区间终点:host 读(record、额外拷回)、携带输出(@t+1 状态)、或从 -1 起的非状态槽(值要留给下一步)→ 到 L;
  @t 携带输入用完即死(下一步的 @t 由对换从 @t+1 得到);
  否则到最后一个事件。
- 从未被任何发射写过的槽 = 静态数据(盒、1/m、键表、组索引、描述符…),两阶段全程存活。
- 槽对换对 (X@t, X@t+1):每块内存隔一步换一次角色,所以两者的区间都取并集;若两者原区间在两阶段都不相交,
  则**合并**成同一块(对换变成空操作)。

分配:按字节数从大到小(同大小按槽号)贪心找最低的对齐偏移,使与已放置且区间相交的槽不重叠。≥ 256 字节的块
对齐 256(同 cudaMalloc),更小的块对齐 16。
复核 verify():从发射表重算区间(不信任 plan() 的中间结果),检查一切地址重叠的父槽对区间不相交
(或是合法合并的对换对),诊断 KC-E002(ref R-02,arena 版)。执行器只运行复核通过的内存计划。
"""
from __future__ import annotations

from ..api.diagnostics import d, sorted_unique
from ..backends.cuda import binding_table as bt

ALIGN = 256
STATE_NAMES = ("positions", "velocities", "forces")

# 发射记录各槽位的角色(与 kc_api.h 布局一致):W = 整块覆盖写,A = 累加(读改写),S = 发射内 scratch,
# P = 写进共享块的一部分(energy partial 块;按 use 计),其余非 -1 槽位 = 读。
_ROLES = {
    "force_zero": {0: "W"},
    "harmonic_bond": {3: "A", 4: "S", 5: "W"},
    "lj_cutoff": {4: "A", 5: "S", 6: "W"},
    "cv_distance_bias": {2: "A", 3: "W", 4: "W"},
    "cv_contact_bias": {4: "A", 5: "S", 6: "W", 7: "W"},
    "rmsd_observer": {3: "W"},
    "vv_v_half": {3: "W"},
    "vv_v_half2": {3: "W"},
    "vv_x": {2: "W"},
    "energy_reduce": {0: "W"},
    "kinetic_energy": {2: "S", 3: "W"},
    "kc_tpl_distance_batch": {4: "A", 5: "P", 6: "W"},
    "kc_tpl_contact_batch": {5: "A", 6: "S", 7: "P", 8: "W"},
    "kc_tpl_kick_drift": {4: "W", 5: "W"},
    "kc_tpl_contact_block": {5: "A", 6: "P", 7: "W"},
    "cv_torsion_bias": {3: "A", 4: "W", 5: "W"},          # ABI 12
    "kc_tpl_torsion_batch": {4: "A", 5: "P", 6: "W"},
    "kc_tpl_torsion_shared": {4: "A", 5: "P", 6: "W"},  # ABI 13:槽布局同 torsion batch
    "cv_torsion_table_bias": {4: "A", 5: "W", 6: "W"},  # ABI 15(s3 系数表:只读;在 OpenMM 里映射到运行期表)
    "cv_table_bias": {5: "S", 6: "A", 7: "W", 8: "W"},  # ABI 15(s4 系数表,同上;s5 rmsd 轴补全坐标 scratch)
    "cv_rmsd_bias": {4: "S", 5: "A", 6: "W", 7: "W"},   # ABI 15(s4 补全后的组坐标 scratch)
    "cv_bias": {4: "S", 5: "A", 6: "W", 7: "W"},        # ABI 15(s4 同 cv_table_bias 的 scratch)
    "kc_tpl_cv_group": {4: "S", 5: "A", 6: "P", 7: "W"},  # ABI 16(s4 节点状态与工作区 scratch;s8..s11 系数表只读)
}
_OP_NAME = {v: k for k, v in bt.OPCODES.items()}


def _align(x):
    """≥ 256 字节的块按 256 对齐(与 cudaMalloc 相同);更小的块(record、partial)按 16 对齐。"""
    a = ALIGN if x >= ALIGN else 16
    return (x + a - 1) // a * a


def _parent(plan, s):
    return plan.slot_view[s][0] if s in plan.slot_view else s


def _events(plan, table):
    """[(pos, parent, 'def'|'use')]:按发射记录与角色表推事件。"""
    ev = []
    for pos, (_lbl, L) in enumerate(table):
        roles = _ROLES[_OP_NAME[L.op]]
        for k in range(12):
            s = L.slots[k]
            if s < 0:
                continue
            p = _parent(plan, s)
            r = roles.get(k, "R")
            if r in ("W", "S") and s not in plan.slot_view:
                ev.append((pos, p, "def"))
            else:  # 读、累加、经视图的部分写、写进共享块
                ev.append((pos, p, "use"))
    return ev


def _intervals(plan, host_reads):
    """返回 (parents, static, step_iv, boot_iv, pairs):iv = {父槽: [(a, b)…]}。"""
    parents = sorted({i for i in range(len(plan.slot_keys)) if i not in plan.slot_view})
    L, B = len(plan.step), len(plan.boot)
    sev, bev = _events(plan, plan.step), _events(plan, plan.boot)
    written = _written_parents(plan)
    state = {plan.key_slot(f"{n}@{e}") for n in STATE_NAMES for e in ("t", "t+1")}
    static = [p for p in parents if p not in written and p not in state]  # @t 状态只靠对换得值,不是静态
    carried_in = {plan.key_slot(f"{n}@t") for n in STATE_NAMES}
    carried_out = {plan.key_slot(f"{n}@t+1") for n in STATE_NAMES}
    hread = {_parent(plan, s) for s in host_reads}

    def phase(events, end, start_live, end_live, consumed_in=frozenset()):
        """consumed_in:从 -1 起、但用完即死的槽(@t 携带输入:下一步的 @t 由对换从 @t+1 得到)。"""
        by = {}
        for pos, p, k in events:
            by.setdefault(p, []).append((pos, k))
        iv = {}
        for p in parents:
            if p in static:
                iv[p] = [(-1, end)]
                continue
            evs = sorted(by.get(p, []))
            if not evs:
                iv[p] = [(-1, end)] if (p in start_live and p in end_live) else \
                        ([(-1, -1)] if p in start_live else ([(end, end)] if p in end_live else []))
                continue
            first_pos, first_kind = evs[0]
            lo = -1 if (p in start_live or first_kind == "use") else first_pos
            persist = lo == -1 and p not in consumed_in  # 读到上一步留下的值 → 也要留给下一步
            hi = end if (p in end_live or persist) else evs[-1][0]
            iv[p] = [(lo, hi)]
        return iv

    # step:@t 携带输入从 -1 起;@t+1 携带输出与 host 读到 L
    step_iv = phase(sev, L, carried_in, carried_out | hread, carried_in)
    # boot:上传的初值(有 host 数据的槽)从 -1 起;交给 step 0 的(step 阶段从 -1 起的)到 B
    uploaded = set(plan.slot_host)
    to_step = {p for p, ivs in step_iv.items() if any(a == -1 for a, _ in ivs)}
    boot_iv = phase(bev, B, uploaded, to_step)
    pairs = [(plan.key_slot(f"{n}@t"), plan.key_slot(f"{n}@t+1")) for n in STATE_NAMES]
    return parents, static, step_iv, boot_iv, pairs


def _written_parents(plan):
    """被任何发射(boot 或 step)写过的父槽:W / S / A / P 角色,含经视图的写。其余父槽 = 静态数据。"""
    out = set()
    for table in (plan.step, plan.boot):
        for _lbl, L in table:
            for k, r in _ROLES[_OP_NAME[L.op]].items():
                if L.slots[k] >= 0:
                    out.add(_parent(plan, L.slots[k]))
    return out


def _overlap(ia, ib):
    return any(a0 <= b1 and b0 <= a1 for a0, a1 in ia for b0, b1 in ib)


def _conflict(x, y, step_iv, boot_iv):
    return _overlap(step_iv[x], step_iv[y]) or _overlap(boot_iv[x], boot_iv[y])


def _effective(plan, host_reads):
    """区间 + 对换并集 + 合并判定。返回 (parents, static, step_iv, boot_iv, merged{a: b})。"""
    parents, static, s_iv, b_iv, pairs = _intervals(plan, host_reads)
    merged = {}
    for a, b in pairs:
        if not _conflict(a, b, s_iv, b_iv):
            merged[b] = a  # b 与 a 同址
        u_s, u_b = s_iv[a] + s_iv[b], b_iv[a] + b_iv[b]
        s_iv[a] = s_iv[b] = u_s
        b_iv[a] = b_iv[b] = u_b
    return parents, static, s_iv, b_iv, merged


def plan_memory(plan, host_reads=()):
    """返回内存计划 {"offsets": {父槽: 字节偏移}, "arena_bytes", "merged": [[a, b]…],
    "unplanned_bytes": 各父槽单独分配的字节数之和, "static_bytes", "intervals": {...}}。"""
    parents, static, s_iv, b_iv, merged = _effective(plan, host_reads)
    size = {p: _align(max(plan.slot_nbytes[p], 8)) for p in parents}
    items = [p for p in parents if p not in merged]
    items.sort(key=lambda p: (-size[p], p))
    placed = []  # (p, off)
    offsets = {}
    for p in items:
        cands = sorted({0} | {o + size[q] for q, o in placed})
        for off in cands:
            ok = all(not (off < o + size[q] and o < off + size[p])
                     for q, o in placed if _conflict(p, q, s_iv, b_iv))
            if ok:
                break
        offsets[p] = off
        placed.append((p, off))
    for b, a in merged.items():
        offsets[b] = offsets[a]
    arena = max((offsets[p] + size[p] for p in parents), default=0)
    return {
        "offsets": offsets,
        "arena_bytes": int(arena),
        "merged": sorted([plan.slot_keys[a], plan.slot_keys[b]] for b, a in merged.items()),
        "unplanned_bytes": int(sum(max(plan.slot_nbytes[p], 8) for p in parents)),
        "static_bytes": int(sum(size[p] for p in static)),
        "intervals": {plan.slot_keys[p]: {"step": s_iv[p], "boot": b_iv[p]} for p in parents},
    }


def verify(plan, mplan, host_reads=()):
    """独立复核(R-02 arena 版):从发射表重算区间,检查地址重叠的父槽对。返回诊断列表(空 = 通过)。"""
    parents, _static, s_iv, b_iv, _m = _effective(plan, host_reads)
    raw = _intervals(plan, host_reads)
    s_raw, b_raw = raw[2], raw[3]
    pairs = {frozenset(pr) for pr in raw[4]}
    off = mplan["offsets"]
    out = []
    for p in parents:
        if p not in off:
            out.append(d("KC-E002", f"/memory/{plan.slot_keys[p]}", "父槽没有分配偏移", ref="R-02"))
            continue
        need = ALIGN if plan.slot_nbytes[p] >= ALIGN else 16
        if off[p] % need or off[p] + plan.slot_nbytes[p] > mplan["arena_bytes"]:
            out.append(d("KC-E002", f"/memory/{plan.slot_keys[p]}",
                         f"偏移 {off[p]} 未对齐 {need} 或越出 arena", ref="R-02"))
    for i, x in enumerate(parents):
        for y in parents[i + 1:]:
            if x not in off or y not in off:
                continue
            nx, ny = max(plan.slot_nbytes[x], 8), max(plan.slot_nbytes[y], 8)
            if not (off[x] < off[y] + ny and off[y] < off[x] + nx):
                continue
            if frozenset((x, y)) in pairs:
                if off[x] == off[y] and nx == ny and not (_overlap(s_raw[x], s_raw[y]) or
                                                          _overlap(b_raw[x], b_raw[y])):
                    continue  # 合法合并的对换对
                why = "对换对同址但原区间相交,或部分重叠"
            elif _conflict(x, y, s_iv, b_iv):
                why = "区间相交"
            else:
                continue
            out.append(d("KC-E002", f"/memory/{plan.slot_keys[x]}+{plan.slot_keys[y]}",
                         f"{plan.slot_keys[x]} 与 {plan.slot_keys[y]} 地址重叠且{why}"
                         f"(step {s_iv[x]} / {s_iv[y]},boot {b_iv[x]} / {b_iv[y]})", ref="R-02"))
    return sorted_unique(out)
