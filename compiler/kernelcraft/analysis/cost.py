"""V1-6 Cost model v1 + 融合计划选择(RFC §3.2 / §6;docs/KERNELCRAFT_V1_PLAN_DRAFT.md §4 V1-6)。

V1-2 的 fusion.propose() 给出"合法"的组(能合就合);本模块决定"值不值得合、怎么合":
- 每个 batch 组按 greedy 两两合并 + beam(RFC §3.2"greedy pairwise merging + beam search")划分成子组,
  每个子组在可用 lowering 中选预测最快的:unfused(逐个 B1 kernel)/ batch(三段模板)/ block(单 block 融合,
  V1-6 新模板,F5);chain 组比较融合与否。
- 所有决定连同各选项的预测时间写进计划(RFC §14 Explain Plan:为什么合、为什么不合)。

模型(启发式,不当作精确 latency;RFC §3.2):单 stream、每步一次同步时,步长 ≈ 各 kernel 时间之和,
    t_kernel = max(t_launch, T_k(w)),T_k = 各标定点之间的分段线性插值(最小点以下取最小点的值,不外推)
- t_launch:背靠背空 kernel 的每次发射时间(microbench kind 0)。
- w = 最忙那个 SM 上的工作量:铺满 grid 的 kernel(contact s / f)w = ⌈活跃 block 数 / SM 数⌉ × min(256, 最大对数);
  每算子一个 block 的 kernel(归约、单 block 融合)w = max(最大对数, 总对数 / SM 数);
  distance 批量 w = 算子数;逐元素链 w = N。空 block 的成本按 0 计(microbench kind 1 实测:1024 个空 block 与 1 个同价)。
- T_k:每种 kernel 在覆盖实际尺寸的 5–8 个 microbench 点上测量,另有 2 个检验点不参与拟合(误差写进常数表)。
  (初版用两点直线 t0 + c·w;fulda 上 f kernel 截距为负、外推到 64 对得负值,选错 lowering,2026-11-15 改为分段线性。)
- 资源(寄存器、local spill、驻留 block 数)读自二进制(kc_kernel_info);有 spill 或驻留数为 0 的 lowering 判为不可行。
- unfused 的 contact 用同式 batch kernel 的常数近似(cv.cu 与模板同式同序;未单独标定,见 RESULTS)。
DRAM 流量只在逐元素链里起作用,已含在链的 c·N 里(kick∘drift 少读一次 v_half)。
"""
from __future__ import annotations

import ctypes as C
import math

from . import fusion
from ..api import operators_registry as reg
from ..lowering import templates as tpl

BLOCK = 256
# kc_kernel_info 的 id(templates.cu)
KERNEL_IDS = {"s": 0, "reduce": 1, "f": 2, "block": 3, "dist": 4, "kick_drift": 5, "kick": 6,
              "drift": 7, "empty": 8, "tors": 9, "tsh": 10,  # tors:ABI 12(M-D 第二段);tsh:ABI 13 共享模板
              "cvg": 11, "cvb": 12}  # ABI 16(2026-12-16,P2.1):cv_group、单个 cv_bias(k_cv_table)
# microbench:kind、拟合点(param)、检验点(param,不参与拟合)。点覆盖实际用到的尺寸(小 contact 16–64 对起),
# 2026-11-15 fulda 上两点直线外推到最小点以下得出负值、选错 lowering 后改为多点分段线性(见 RESULTS)。
_MB = {
    "s": (2, (16, 64, 256, 4096, 17408, 69632, 278528), (1024, 139264)),
    "f": (4, (16, 64, 256, 4096, 17408, 69632, 278528), (1024, 139264)),
    "reduce": (3, (16, 64, 256, 1024, 4096, 16384, 65536, 262144), (512, 32768)),
    "block": (5, (16, 64, 256, 1024, 4096, 16384), (512, 8192)),
    "dist": (8, (1, 2, 4, 16, 32), (8, 24)),
    "tors": (9, (1, 2, 4, 16, 32, 192, 1536, 12288), (8, 24, 768)),   # ABI 12;大点 2026-12-16(P1.3,与 tsh 对照)
    # 2026-12-16(P1.3):二面角共享模板,param = 唯一二面角数 u(每个 3 个成员);w = u(一个唯一二面角一个 warp)。
    # 点覆盖 C2(8)到上千;tors 的点只到 32 个算子,大 batch 沿最后一段斜率外推(_interp),这里给 tors 也加大点见下。
    "tsh": (10, (1, 2, 4, 8, 16, 64, 256, 1024), (32, 512)),
    # 2026-12-16(P2.1 / P2.4):cv_group,param = 唯一距离节点数 u(每个节点 2 个消费者);w = max(唯一小节点数, ⌈消费者数 / 2⌉)。
    # cvb:单个 cv_bias(距离、harmonic)一次发射,param 忽略(一个点)。
    "cvg": (11, (1, 2, 4, 8, 16, 32, 64, 128, 256, 1024), (12, 48, 512)),
    "cvb": (12, (1,), ()),
    "kick_drift": (6, (1000, 4096, 10648, 32768, 49152, 65536, 81920, 110592, 221184, 442368),
                   (2048, 40000, 160000)),
    "kick": (7, (1000, 4096, 10648, 32768, 49152, 65536, 81920, 110592, 221184, 442368),
             (2048, 40000, 160000)),
}
# kc_tpl_drift 与 kick 同形(逐元素、读 2 写 1),用 kick 的常数(差 1 个输入数组;见 RESULTS)
_ALIAS = {"drift": "kick"}


def _w_grid(nps, n_sm):
    """铺满 grid 的 contact kernel:最忙 SM 上的活跃 lane 数 = ⌈活跃 block 数 / SM 数⌉ × min(256, 最大对数)
    (FP64 吞吐受限时成本与活跃 lane 数成正比;空 block 计 0)。"""
    act = sum(math.ceil(p / BLOCK) for p in nps)
    return math.ceil(act / n_sm) * min(BLOCK, max(nps))


def _w(kind, param, n_sm):
    if kind in ("s", "f"):
        return _w_grid([param], n_sm)
    return param  # reduce / block:单 block,w = 对数;dist:算子数;链:N


def _interp(pts, w):
    """分段线性:pts = [[w, t]…] 按 w 升序、w 唯一;w ≤ 最小点取最小点的值(不外推),超出最大点沿最后一段斜率延伸。"""
    if w <= pts[0][0] or len(pts) == 1:
        return pts[0][1]
    for (w0, t0), (w1, t1) in zip(pts, pts[1:]):
        if w <= w1:
            return t0 + (t1 - t0) * (w - w0) / (w1 - w0)
    (w0, t0), (w1, t1) = pts[-2], pts[-1]
    return t1 + (t1 - t0) * (w - w1) / (w1 - w0)


def interp_grid(entry, which, x, y):
    """cv_nodes 标定表(runtime/cv_node_bench.py)的双线性插值:先沿 x 再沿 y,各自按 _interp 的规则
    (小于最小点取最小点,超出最大点沿最后一段斜率)。which = "single" | "group"。"""
    rows = [[yy, _interp(list(zip(entry["x"], row)), x)] for yy, row in zip(entry["y"], entry[which])]
    return _interp(rows, y)


def calibrate(lib, reps=200, budget_us=50000.0):
    """在当前 GPU 上跑 microbench,返回常数表(可 JSON 化;执行层工件,含机器相关数值)。
    每个点先用 3 次发射估时,再取 reps = clamp(budget / 估时, 5, reps) 次正式测量。"""
    out, sm = (C.c_int * 4)(), (C.c_int * 1)()
    res = {}
    for name, kid in KERNEL_IDS.items():
        if name == "tors" and int(lib.raw("kc_abi_version")) < 12:
            continue
        if name == "tsh" and int(lib.raw("kc_abi_version")) < 13:
            continue
        if name in ("cvg", "cvb") and int(lib.raw("kc_abi_version")) < 16:
            continue
        lib.call("kc_kernel_info", kid, out, sm)
        res[name] = {"regs": out[0], "local_bytes": out[1], "shared_bytes": out[2],
                     "blocks_per_sm": out[3]}
    n_sm = int(sm[0])
    ms = C.c_double()

    def mb(kind, param, r=None):
        if r is None:
            lib.call("kc_microbench", kind, param, 3, C.byref(ms))
            r = int(min(reps, max(5, budget_us / max(ms.value * 1000.0, 1e-3))))
        lib.call("kc_microbench", kind, param, r, C.byref(ms))
        return ms.value * 1000.0  # µs

    t_launch = mb(0, 0, reps)
    kern = {}
    for name, (kind, fit, check) in _MB.items():
        if name not in res:  # 库里没有的 kernel(旧 ABI)不标定
            continue
        try:  # 库里没有这个 microbench kind(如 2026-12-16 前编的库没有 kind 10 / 11 / 12):跳过,按未标定处理
            mb(kind, fit[0], 3)
        except Exception:  # noqa: BLE001
            continue
        by_w = {}
        raw = []
        for p in fit:
            w, t = _w(name, p, n_sm), mb(kind, p)
            raw.append([p, w, t])
            by_w.setdefault(w, []).append(t)
        pts = [[w, sum(ts) / len(ts)] for w, ts in sorted(by_w.items())]  # 同 w 的点取平均
        chk = []
        for p in check:
            w, t = _w(name, p, n_sm), mb(kind, p)
            pred = max(t_launch, _interp(pts, w))
            chk.append({"param": p, "w": w, "measured_us": t, "predicted_us": pred,
                        "rel_err": (pred - t) / t})
        kern[name] = {"points": pts, "raw": raw, "check": chk, **res[name]}
    return {"model": "piecewise_linear", "n_sm": n_sm, "t_launch_us": t_launch,
            "idle_block": mb(1, 1024, reps) - t_launch, "kernels": kern, "empty": res["empty"],
            "reps_max": reps, "budget_us": budget_us}


class Model:
    def __init__(self, consts):
        self.k = consts
        self.n_sm = consts["n_sm"]
        self.tl = consts["t_launch_us"]

    def has(self, name):
        """常数表里有没有这个 kernel 的标定(旧常数表没有 tors)。"""
        return _ALIAS.get(name, name) in self.k.get("kernels", {})

    def _feasible(self, name):
        r = self.k["kernels"][_ALIAS.get(name, name)]
        return r["local_bytes"] == 0 and r["blocks_per_sm"] > 0

    def kern(self, name, w):
        r = self.k["kernels"][_ALIAS.get(name, name)]
        if "points" in r and self.k.get("model") == "piecewise_linear":
            return max(self.tl, _interp(r["points"], w))
        return max(self.tl, r["t0_us"] + r["c_us"] * w)  # 两点直线常数表(旧格式;单元测试用)

    # ---- contact
    def contact_unfused(self, nps):
        """逐个 B1 kernel:s(grid)+ 单 block 归约 + f(grid)+ 能量(1 线程)。"""
        return sum(self.kern("s", _w_grid([p], self.n_sm)) + self.kern("reduce", p) +
                   self.kern("f", _w_grid([p], self.n_sm)) + self.tl for p in nps)

    def contact_batch(self, nps):
        if not all(self._feasible(k) for k in ("s", "reduce", "f")):
            return math.inf
        w_red = max(max(nps), sum(nps) / self.n_sm)
        return (self.kern("s", _w_grid(nps, self.n_sm)) + self.kern("reduce", w_red) +
                self.kern("f", _w_grid(nps, self.n_sm)))

    def contact_block(self, nps):
        if not self._feasible("block"):
            return math.inf
        return self.kern("block", max(max(nps), sum(nps) / self.n_sm))

    # ---- distance / chain
    def distance_unfused(self, k):
        return k * self.kern("dist", 1)

    def distance_batch(self, k):
        return self.kern("dist", k) if self._feasible("dist") else math.inf

    # ---- torsion(M-D 第二段;与 distance 同形:每个算子一个线程,batch 一次发射)
    def torsion_unfused(self, k):
        return k * self.kern("tors", 1)

    def torsion_batch(self, k):
        return self.kern("tors", k) if self._feasible("tors") else math.inf

    def torsion_shared(self, ng):
        """2026-12-16(P1.3):共享模板,ng = 分组数(唯一二面角,> 32 个成员的拆开);一个分组一个 warp。
        标定用每个唯一 3 个成员;成员在 warp 里并行算,成员数的影响没有单独标定。"""
        return self.kern("tsh", ng) if self._feasible("tsh") else math.inf

    # ---- cv_group(2026-12-16,P2.1):单 block CV 偏置一族
    def cv_single(self):
        """一个 cv_bias / cv_table_bias / cv_rmsd_bias 单独发射(一个小 CV)的 µs。"""
        return self.kern("cvb", 1)

    def cv_node(self, size, which, pbc=False):
        """2026-12-22(D4):一个组 CV 节点(RMSD、路径、配位数、组心距离、回转半径)比一个小 CV 多花的 µs。size = (种类, x, y)
        (lowering/templates.cv_node_size);which = "single"(单独发射)| "group"(cv_group 里)。常数表没有 cv_nodes
        (旧表、单元测试的合成表)时按一次 cv_bias 发射计,同以前。"""
        t = (self.k.get("cv_nodes") or {}).get(f"pbc{int(bool(pbc))}", {}).get("kinds", {}).get(size[0])
        if t is None:
            return self.cv_single()
        v = interp_grid(t, which, size[1], size[2])
        return max(0.0, v - self.cv_single()) if which == "single" else max(0.0, v)

    def cv_unfused(self, n_ops, group_evals, pbc=False):
        """不分组:每个算子一次发射;组 CV 每次被请求都算一遍。group_evals = 每次请求的节点规模 [(种类, x, y)…]。"""
        return n_ops * self.cv_single() + sum(self.cv_node(s, "single", pbc) for s in group_evals)

    def cv_group(self, n_small, n_consumers, group_nodes, pbc=False):
        """分组:一次 cv_group 发射(小节点每线程一个、消费者每线程一个),唯一组 CV 逐个占用整个 block,增量相加。"""
        w = max(n_small, math.ceil(n_consumers / 2), 1)
        return self.kern("cvg", w) + sum(self.cv_node(s, "group", pbc) for s in group_nodes)

    def chain(self, n, fused):
        if fused:
            return self.kern("kick_drift", n) if self._feasible("kick_drift") else math.inf
        return self.kern("kick", n) + self.kern("drift", n)


def _np_of(op, base_dir=None):
    from ..runtime.executor import _table  # 同一份索引表读取逻辑
    p = op["params"]
    return len(_table(p["group_a"], base_dir)) * len(_table(p["group_b"], base_dir))


def _family(typ):
    """注册表 cost 字段的族名(D1);没有 cost 字段的 type 不参与成本选择。"""
    c = reg.OPERATORS[typ].get("cost")
    if not c:
        raise ValueError(typ)
    return c["family"]


def _size(op, base_dir=None):
    """算子的规模量(注册表 cost.size):pair_count = |group_a|·|group_b|;one = 1。"""
    sz = reg.OPERATORS[op["type"]]["cost"]["size"]
    if sz == "pair_count":
        return _np_of(op, base_dir)
    if sz == "one":
        return 1
    raise ValueError(f"cost.size {sz!r}({op['type']})")


def _opt_contact(model, typ, sizes):
    opt = {"unfused": model.contact_unfused(sizes),
           tpl.lookup("block", typ): model.contact_block(sizes)}
    if len(sizes) > 1:
        opt[tpl.lookup("batch", typ)] = model.contact_batch(sizes)
    return opt


def _opt_distance(model, typ, sizes):
    k = len(sizes)
    opt = {"unfused": model.distance_unfused(k)}
    if k > 1:
        opt[tpl.lookup("batch", typ)] = model.distance_batch(k)
    return opt


def _opt_torsion(model, typ, sizes):
    k = len(sizes)
    opt = {"unfused": model.torsion_unfused(k)}
    if k > 1:
        opt[tpl.lookup("batch", typ)] = model.torsion_batch(k)
    return opt


def _opt_torsion_shared(model, typ, sizes):
    """2026-12-16(P2.3):划分单位是"同一个二面角的全部成员"(sizes = 每个单位的成员数)。子组可选:逐个发射、batch、
    共享模板(子组里有重复二面角、且有 tsh 标定时);共享模板按分组数 ng = Σ ⌈单位大小 / 32⌉ 计。"""
    k = sum(sizes)
    opt = {"unfused": model.torsion_unfused(k)}
    if k > 1:
        opt[tpl.lookup("batch", typ)] = model.torsion_batch(k)
    if any(s > 1 for s in sizes) and model.has("tsh"):
        opt["kc_tpl_torsion_shared"] = model.torsion_shared(sum(math.ceil(s / tpl.TSH_MAX) for s in sizes))
    return opt


# 成本族用到的标定 kernel(常数表里缺任何一个 = 这个族没有标定)
FAMILY_KERNELS = {"contact": ("s", "reduce", "f", "block"), "distance": ("dist",), "torsion": ("tors",)}


def family_calibrated(model, family):
    return all(model.has(k) for k in FAMILY_KERNELS.get(family, ()))


# 成本族 → (子组选项, 融合组预测, 单个未融合预测);新族在这里加一行(带标定 kernel)
FAMILIES = {
    "torsion": (_opt_torsion,
                lambda model, typ, low, sizes: model.torsion_batch(len(sizes)),
                lambda model, size: model.torsion_unfused(1)),
    "contact": (_opt_contact,
                lambda model, typ, low, sizes: model.contact_block(sizes)
                if low == tpl.lookup("block", typ) else model.contact_batch(sizes),
                lambda model, size: model.contact_unfused([size])),
    "distance": (_opt_distance,
                 lambda model, typ, low, sizes: model.distance_batch(len(sizes)),
                 lambda model, size: model.distance_unfused(1)),
}


def _options(model, typ, sizes):
    """子组的可选 lowering 与预测 µs:{lowering 符号或 "unfused": µs}。"""
    return FAMILIES[_family(typ)][0](model, typ, sizes)


def _best(opts):
    return min(sorted(opts.items()), key=lambda kv: kv[1])  # 同价按名字定序(确定性)


def _partition_uniform(model, typ, members, size, beam, opt_fn=None):
    """_partition 的等规模版(2026-12-16,P1.3):所有成员规模相同时,划分的代价只取决于各子组的成员数,
    状态取子组大小的多重集合 ((大小, 个数), ...)(大小降序),算法同 _partition(贪心两两合并 + beam,同样的停止条件;
    候选按 (总预测, 状态) 排序),最后把成员按 sorted(members) 依次分给各子组(大的在前)。原版对每个状态试所有成员组合,
    实测 96 个成员 71 s、192 个约 20 min;这里只试不同大小的组合,代价按多重集合计算。"""
    memo = {}

    def gcost(m):
        if m not in memo:
            memo[m] = _best((opt_fn or _options)(model, typ, [size] * m))[1]
        return memo[m]

    def cost(st):
        return sum(c * gcost(m) for m, c in st)

    def merge(st, a, b):
        cnt = dict(st)
        for v in (a, b):
            cnt[v] -= 1
            if cnt[v] == 0:
                del cnt[v]
        cnt[a + b] = cnt.get(a + b, 0) + 1
        return tuple(sorted(cnt.items(), reverse=True))

    start = ((1, len(members)),)
    start_cost = cost(start)
    beam_states = [(start_cost, start)]
    best = beam_states[0]
    levels = 0
    while True:
        cand = {}
        for _c, st in beam_states:
            vals = [m for m, _ in st]
            cnt = dict(st)
            for i, a in enumerate(vals):
                for b in vals[i:]:
                    if a == b and cnt[a] < 2:
                        continue
                    merged = merge(st, a, b)
                    if merged not in cand:
                        cand[merged] = cost(merged)
        if not cand:
            break
        nxt = sorted((c, st) for st, c in cand.items())[:beam]
        if nxt[0][0] >= best[0]:
            break
        best = nxt[0]
        beam_states = nxt
        levels += 1
    order = sorted(members)
    part, k = [], 0
    for m, c in best[1]:
        for _ in range(c):
            part.append(tuple(sorted(order[k:k + m])))
            k += m
    return tuple(sorted(part)), best[0], {"start_us": start_cost, "levels": levels, "uniform": True}


def _partition(model, typ, members, sizes, beam, opt_fn=None):
    """greedy 两两合并 + beam:状态 = 子组划分;每层对 beam 内每个状态试全部两两合并,
    保留总预测时间最小的 beam 个;没有任何合并能降低总时间时停止。返回 (划分, 总 µs, 搜索记录)。
    成员规模全相同时走 _partition_uniform(同一算法,状态按子组大小,2026-12-16)。"""
    if len(members) > 2 and len({sizes[m] for m in members}) == 1:
        return _partition_uniform(model, typ, members, sizes[members[0]], beam, opt_fn)
    fn = opt_fn or _options

    def cost(part):
        return sum(_best(fn(model, typ, [sizes[m] for m in g]))[1] for g in part)

    start = tuple(sorted((m,) for m in members))
    start_cost = cost(start)
    beam_states = [(start_cost, start)]
    best = beam_states[0]
    levels = 0
    while True:
        cand = {}
        for _c, part in beam_states:
            for i in range(len(part)):
                for j in range(i + 1, len(part)):
                    merged = tuple(sorted(part[:i] + part[i + 1:j] + part[j + 1:] +
                                          (tuple(sorted(part[i] + part[j])),)))
                    if merged not in cand:
                        cand[merged] = cost(merged)
        if not cand:
            break
        nxt = sorted((c, p) for p, c in cand.items())[:beam]
        if nxt[0][0] >= best[0]:
            break
        best = nxt[0]
        beam_states = nxt
        levels += 1
    return best[1], best[0], {"start_us": start_cost, "levels": levels}


def _torsion_units(ir, members, base_dir):
    """2026-12-16(P2.3):按二面角键(analysis/cse.py 的口径)把成员聚成划分单位,{单位 id: [成员…]}(按首个成员的拓扑序)。"""
    ops = {o["id"]: o for o in ir["operators"]}
    units, where = {}, {}
    for m in members:
        a = tuple(tpl.torsion_atoms(ops[m]["params"], base_dir))
        key = min(a, tuple(reversed(a)))
        if key not in where:
            where[key] = f"u{len(where):05d}"
            units[where[key]] = []
        units[where[key]].append(m)
    return units


def _torsion_partition(model, ir, typ, members, beam, base_dir, share):
    """一组 cv_torsion_bias 的最优划分:[(成员, 选项 µs, 选定 lowering, 规模)…] 与总预测、搜索记录。
    share = True 时划分单位是"同一个二面角的全部成员",共享模板作为子组选项(P2.3);否则同原来(单位 = 单个成员)。"""
    pos = {oid: i for i, oid in enumerate(ir["topo_order"])}
    if share:
        units = _torsion_units(ir, members, base_dir)
        sizes = {u: len(ms) for u, ms in units.items()}
        part, total, info = _partition(model, typ, sorted(units), sizes, beam, _opt_torsion_shared)
        groups = [sorted([m for u in g for m in units[u]], key=pos.__getitem__) for g in part]
        out = []
        for g, ug in zip(groups, part):
            opts = _opt_torsion_shared(model, typ, [sizes[u] for u in ug])
            out.append((g, opts, _best(opts)[0], [sizes[u] for u in ug]))
        return out, total, {**info, "units": len(units)}
    sizes = {m: 1 for m in members}  # 二面角的规模量是 one
    part, total, info = _partition(model, typ, members, sizes, beam)
    out = []
    for g in part:
        g = sorted(g, key=pos.__getitem__)
        opts = _options(model, typ, [1] * len(g))
        out.append((g, opts, _best(opts)[0], [1] * len(g)))
    return out, total, info


def _cvgroup_cost(model, ir, members, base_dir, refs=None, pbc=False):
    """(分组 µs, 不分组 µs, 统计):cvgroup 的两个选项(P2.1)。refs:{算子名: 参照 / 帧}(同 executor.lower)。"""
    ops = {o["id"]: o for o in ir["operators"]}
    types = [ops[m]["type"] for m in members]
    prm = [ops[m]["params"] for m in members]
    rl = [(refs or {}).get(ops[m]["name"]) for m in members]
    req, uniq, small, grp = tpl.cv_group_stats(types, prm, base_dir, rl)
    evals, nodes = [], {}  # 组 CV:每次请求的规模;唯一节点的规模
    for typ_, p_, r_ in zip(types, prm, rl):
        for key, kind, a, ex, _o in tpl.cv_nodes_of(typ_, p_, base_dir, r_):
            if kind not in ("torsion", "distance", "angle"):
                evals.append(tpl.cv_node_size(kind, a, ex))
                nodes[key] = evals[-1]
    return (model.cv_group(small, len(members), list(nodes.values()), pbc), model.cv_unfused(len(members), evals, pbc),
            {"requested_nodes": req, "unique_nodes": uniq, "unique_small": small, "unique_group": grp})


def select(ir, fplan, model, beam=4, base_dir=None, constraints=None, torsion_share=False, refs=None,
           pbc=False):
    """按 cost model 改写 V1-2 融合计划:batch 组 → 子组 + 选定 lowering;chain 组 → 融合或不融合。
    返回新计划(结构同 fusion.propose,accepted 组带 "predicted_us";另加 "decisions" 解释每个原组)。
    2026-12-16:
    - torsion_share(P2.3):二面角组的划分单位改成"同一个二面角的全部成员",共享模板 kc_tpl_torsion_shared 作为子组选项
      进入划分搜索(原来是划分之后才对整组二选一,force_region._choose_torsion_cse)。
    - cvgroup 组(P2.1):比较一次 cv_group 发射与逐个发射;组里登记了 "join"(与组内节点共用二面角的 cv_torsion_bias)
      时,比较"并入 cvgroup"与"留在二面角组"两种整体配置的总预测,取小的(P2.3,共享计算候选进划分)。"""
    ops = {o["id"]: o for o in ir["operators"]}
    pos = {oid: i for i, oid in enumerate(ir["topo_order"])}
    n = next(b for b in ir["buffers"] if b["name"] == "positions")["shape"][0]
    accepted, decisions = [], []
    groups_in = [dict(g) for g in fplan["accepted"]]
    # ---- P2.3:cv_torsion_bias 并入 cvgroup 还是留在二面角组
    tors_calib = family_calibrated(model, "torsion")
    cv_calib = model.has("cvg") and model.has("cvb")
    for g in groups_in:
        if g["kind"] != "cvgroup" or not g.get("join") or not (tors_calib and cv_calib):
            continue
        J = [m for m in g["join"] if not any(m in h["members"] for h in groups_in if h["kind"] == "cvgroup")]
        tg = [h for h in groups_in if h["kind"] == "batch" and h["types"][0] == "cv_torsion_bias"]
        tmem = sorted({m for h in tg for m in h["members"]} | set(J), key=pos.__getitem__)
        rest = [m for m in tmem if m not in J]
        _p0, t_stay, _i0 = _torsion_partition(model, ir, "cv_torsion_bias", tmem, beam, base_dir, torsion_share)
        t_rest = (_torsion_partition(model, ir, "cv_torsion_bias", rest, beam, base_dir, torsion_share)[1]
                  if rest else 0.0)
        c_stay = min(_cvgroup_cost(model, ir, g["members"], base_dir, refs, pbc)[:2])
        joined = sorted(g["members"] + J, key=pos.__getitem__)
        c_join = min(_cvgroup_cost(model, ir, joined, base_dir, refs, pbc)[:2])
        stay, join = t_stay + c_stay, t_rest + c_join
        diags = fusion.check_group(ir, "cvgroup", joined, constraints)
        do = join < stay and not diags
        decisions.append({"group": g["id"], "kind": "cvgroup_join", "candidates": J,
                          "options_us": {"join": join, "stay": stay}, "chosen": "join" if do else "stay",
                          "why": (f"并入 cvgroup 预测 {join:.2f} µs < 留在二面角组 {stay:.2f} µs" if do else
                                  (f"留在二面角组 {stay:.2f} µs ≤ 并入 {join:.2f} µs" if not diags else
                                   "并入后的组不合法:" + "; ".join(x.message for x in diags)))})
        if do:
            g["members"], g["types"] = joined, [ops[m]["type"] for m in joined]
            for h in tg:
                h["members"] = [m for m in h["members"] if m not in J]
                h["types"] = [ops[m]["type"] for m in h["members"]]
    groups_in = [h for h in groups_in if h["members"]]
    # 不在任何组里的可融合 CV(V1-2 只为 ≥ 2 个成员建 batch 组)也评估单成员 lowering(如单 block 融合)
    grouped = {m for g in groups_in for m in g["members"]}
    nf = set((constraints or {}).get("no_fuse", ()))
    singles = [{"id": f"fs-{oid}", "kind": "batch", "members": [oid], "types": [ops[oid]["type"]],
                "lowering": None}
               for oid in ir["topo_order"]
               if ops[oid]["type"] in reg.batch_types() and oid not in grouped
               and ops[oid]["name"] not in nf]
    for g in groups_in + singles:
        typ = g["types"][0]
        if g["kind"] == "chain":
            tf, tu = model.chain(n, True), model.chain(n, False)
            keep = tf < tu
            decisions.append({"group": g["id"], "kind": "chain", "members": g["members"],
                              "options_us": {g["lowering"]: tf, "unfused": tu},
                              "chosen": g["lowering"] if keep else "unfused",
                              "why": "融合省一次发射与一次 v_half 读" if keep else "预测不省时间"})
            if keep:
                accepted.append({**g, "predicted_us": tf})
            continue
        if g["kind"] == "cvgroup":
            if not cv_calib:
                accepted.append({**g, "predicted_us": None})
                decisions.append({"group": g["id"], "kind": "cvgroup", "members": g["members"],
                                  "chosen": g["lowering"], "why": "cv_group 没有标定(cvg / cvb):按合法性默认分组,预测不完整"})
                continue
            tg_, tu_, st = _cvgroup_cost(model, ir, g["members"], base_dir, refs, pbc)
            keep = tg_ < tu_
            decisions.append({"group": g["id"], "kind": "cvgroup", "members": g["members"], **st,
                              "options_us": {g["lowering"]: tg_, "unfused": tu_},
                              "chosen": g["lowering"] if keep else "unfused",
                              "why": (f"一次 cv_group 发射预测 {tg_:.2f} µs < 逐个发射 {tu_:.2f} µs" if keep else
                                      f"逐个发射预测 {tu_:.2f} µs ≤ cv_group {tg_:.2f} µs")})
            if keep:
                accepted.append({**g, "predicted_us": tg_})
            continue
        if not family_calibrated(model, _family(typ)):
            # 常数表里没有这个族的标定(旧常数表、新算子):按合法性默认保留 V1-2 的组,不做成本划分;
            # predict_region / choose_backend 把它记为"预测不完整",region_bench.decide 据此自跑实测(D5)
            if g["lowering"] is not None and len(g["members"]) > 1:
                accepted.append({**g, "predicted_us": None})
            decisions.append({"group": g["id"], "kind": "batch", "type": typ, "members": g["members"],
                              "chosen": g["lowering"] if len(g["members"]) > 1 else "unfused",
                              "why": f"成本族 {_family(typ)} 没有标定:按合法性默认融合,预测不完整"})
            continue
        if typ == "cv_torsion_bias" and torsion_share:
            parts, total, info = _torsion_partition(model, ir, typ, g["members"], beam, base_dir, True)
        else:
            sizes = {m: _size(ops[m], base_dir) for m in g["members"]}
            part, total, info = _partition(model, typ, g["members"], sizes, beam)
            parts = []
            for members in part:
                members = sorted(members, key=pos.__getitem__)
                opts = _options(model, typ, [sizes[m] for m in members])
                parts.append((members, opts, _best(opts)[0], [sizes[m] for m in members]))
        sub = []
        for j, (members, opts, low, szs) in enumerate(sorted(parts, key=lambda e: pos[e[0][0]])):
            t_ = opts[low]
            entry = {"members": members, "sizes": szs, "options_us": opts, "chosen": low}
            if low != "unfused":
                kind = "batch"
                diags = fusion.check_group(ir, kind, members, constraints)
                if diags:  # 子组合法性复核(信任锚:不依赖"原组合法 ⇒ 子集合法")
                    entry["chosen"], entry["rejected"] = "unfused", [x.to_dict() for x in diags]
                else:
                    accepted.append({"id": f"{g['id']}.{j}", "kind": kind, "members": members,
                                     "types": [typ] * len(members), "lowering": low,
                                     "predicted_us": t_})
            sub.append(entry)
        decisions.append({"group": g["id"], "kind": "batch", "type": typ,
                          "members": g["members"], "beam": beam, "levels": info["levels"],
                          "all_singleton_us": info["start_us"], "chosen_total_us": total,
                          "subgroups": sub, **({"torsion_share": True, "units": info.get("units")}
                                               if typ == "cv_torsion_bias" and torsion_share else {})})
    out = {k: v for k, v in fplan.items() if k != "accepted"}
    out["accepted"] = sorted(accepted, key=lambda g: pos[g["members"][0]])
    out["decisions"] = decisions
    out["cost_model"] = {"n_sm": model.n_sm, "t_launch_us": model.tl, "beam": beam}
    return out


def predict_plan(model, ir, fplan, base_dir=None):
    """整个计划里 CV 与 VV 链部分的预测 µs(其余算子不随融合计划变化,不计)。fplan=None = B1。"""
    ops = {o["id"]: o for o in ir["operators"]}
    n = next(b for b in ir["buffers"] if b["name"] == "positions")["shape"][0]
    grouped = set()
    tot = 0.0
    for g in (fplan or {}).get("accepted", []):
        grouped |= set(g["members"])
        typ, low = g["types"][0], g["lowering"]
        if low in ("kc_tpl_torsion_shared", "kc_tpl_cv_group"):  # 2026-12-16:预测由 cost.select 记在组上
            tot += g.get("predicted_us") or 0.0
            continue
        if g["kind"] == "chain":
            tot += model.chain(n, True)
        elif family_calibrated(model, _family(typ)):
            sizes = [_size(ops[m], base_dir) for m in g["members"]]
            tot += FAMILIES[_family(typ)][1](model, typ, low, sizes)
    if not ({"vv_v_half", "vv_x"} & {ops[m]["type"] for m in grouped}):
        tot += model.chain(n, False)
    for o in ir["operators"]:
        if o["id"] in grouped or not reg.OPERATORS[o["type"]].get("cost"):
            continue
        if family_calibrated(model, _family(o["type"])):
            tot += FAMILIES[_family(o["type"])][2](model, _size(o, base_dir))
    return tot


# ---------------------------------------------------------------------------
# M-D 第二段 D4(docs/PLAN_2026-11-22_MD2_FOUNDATION.md):力区域(接进 MOLINKForce 的 KERNELCRAFT 计划)的成本,
# 加上"KERNELCRAFT 路径固定开销"与"不走 KERNELCRAFT"的备选后端,三方比较。
# ---------------------------------------------------------------------------

def region_fixed(consts, n):
    """空力区域(force_zero + energy_reduce)在 N 个原子时的 µs(consts["region"],runtime/region_bench.calibrate_region);
    没有标定时 None。分段线性,同 _interp。"""
    reg_c = (consts or {}).get("region")
    if not reg_c or not reg_c.get("points"):
        return None
    return _interp(sorted(reg_c["points"]), n)


def predict_region(model, ir, fplan, base_dir=None):
    """力区域里 CV 部分的预测 µs(不含积分链,不含固定开销)。fplan=None = 不融合。"""
    ops = {o["id"]: o for o in ir["operators"]}
    grouped, tot = set(), 0.0
    for g in (fplan or {}).get("accepted", []):
        if g["kind"] == "chain":
            continue
        grouped |= set(g["members"])
        if g["lowering"] in ("kc_tpl_torsion_shared", "kc_tpl_cv_group"):  # 2026-12-16:预测由 cost.select 记在组上
            tot += g.get("predicted_us") or 0.0
            continue
        if not family_calibrated(model, _family(g["types"][0])):
            continue  # 没有标定:不计(choose_backend 记为预测不完整)
        sizes = [_size(ops[m], base_dir) for m in g["members"]]
        tot += FAMILIES[_family(g["types"][0])][1](model, g["types"][0], g["lowering"], sizes)
    for o in ir["operators"]:
        if o["id"] in grouped or not reg.OPERATORS[o["type"]].get("cost"):
            continue
        if not family_calibrated(model, _family(o["type"])):
            continue
        tot += FAMILIES[_family(o["type"])][2](model, _size(o, base_dir))
    return tot


def _uncalibrated(model, ir):
    """力区域里成本族没有标定的算子(旧常数表遇到新算子)。"""
    return sorted(o["name"] for o in ir["operators"]
                  if not o["elaborated"] and reg.OPERATORS[o["type"]].get("cost")
                  and not family_calibrated(model, _family(o["type"])))


def _uncosted(ir):
    """力区域里没有成本模型的用户算子(黑盒、未声明 cost 的):预测里没法计入。"""
    return sorted(o["name"] for o in ir["operators"]
                  if not o["elaborated"] and o["kind"] == reg.KIND_FORCE
                  and not reg.OPERATORS[o["type"]].get("cost"))


def choose_backend(model, ir, fplan, n, module_overhead_us=0.0, alternatives=None, base_dir=None):
    """三方比较:KERNELCRAFT 融合计划(fplan,cost.select 的结果)、KERNELCRAFT 不融合、调用方给的备选后端
    (alternatives = {名字: µs 或 callable(ir) → µs},例如 OpenMM 原生 Custom*Force 的实测或估计)。
    KERNELCRAFT 两项都加上固定开销 = 空区域标定(region_fixed)+ module_overhead_us(abi.module 的 gather / scatter 与
    float↔double 转换,在 KERNELCRAFT 之外,由调用方给)。
    返回 {"options_us", "chosen", "why", "fixed_us", "missing"};missing 非空(没有空区域标定、有算子没有成本模型)时
    预测不完整,"chosen" 照算但 why 里写明(D5 据此决定是否自跑 benchmark)。"""
    fixed = region_fixed(model.k, n)
    missing = []
    if fixed is None:
        missing.append("region_fixed(没有空区域标定)")
    unc = _uncosted(ir)
    if unc:
        missing.append(f"没有成本模型的算子 {unc}")
    ucal = _uncalibrated(model, ir)
    if ucal:
        missing.append(f"成本族没有标定的算子 {ucal}")
    f_total = (fixed or 0.0) + float(module_overhead_us)
    opts = {"kernelcraft:fused": predict_region(model, ir, fplan, base_dir) + f_total,
            "kernelcraft:unfused": predict_region(model, ir, None, base_dir) + f_total}
    for name, v in (alternatives or {}).items():
        opts[str(name)] = float(v(ir) if callable(v) else v)
    chosen, t = _best(opts)
    others = sorted((k, v) for k, v in opts.items() if k != chosen)
    why = f"预测最快:{chosen} {t:.1f} µs;" + "、".join(f"{k} {v:.1f}" for k, v in others)
    if missing:
        why += f";预测不完整:{'; '.join(missing)}"
    return {"options_us": dict(sorted(opts.items())), "chosen": chosen, "why": why,
            "fixed_us": {"region": fixed, "module_overhead": float(module_overhead_us)}, "missing": missing}
