"""V0 执行器的 Python 侧(03 批次 4;06 §2.7)。

职责只有两件,都在 step 循环之外(A-5:Python 不进每-step 关键路径):
1. lower():StepIR(计划层)→ 发射表。槽 = 一个 buffer 实例 name@epoch
   (positions@t 与 positions@t+1 各一块,V0 不做地址复用,02 §1)或一份静态
   数据(box、键表、排除 CSR、1/m、组索引、ref、scratch)。step 表按
   ir["topo_order"] 全序;boot 表 = 力块(force_zero + 力类算子)把
   positions@t+1 / forces@t+1 换成 @t,产生 step 0 的携带输入 forces@t(06 §2.7)。
   跨 step 推进 = 槽对换 name@t ↔ name@t+1(positions / velocities / forces)。
2. run():分配并上传、一次调用 C++ kc_exec_run 跑完全部 step、取回 record /
   trace / 末态。

record 的 epoch 含义:energy_total、cv_value.* 是 @t+1(本步力块,新坐标);
rmsd.* 是 @t(observer 保持声明落位,读本步开始时的坐标,05 §3 / 06 §2.0)。
"""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..api import operators_registry as reg
from ..backends.cuda import binding_table as bt
from ..ir import buffers as bufs
from ..analysis import fusion as _fusion
from ..lowering import memory as _mem
from ..lowering import templates as _tpl
from ..verification.cross_check import exclusion_csr

# 力块 type = 注册表里 kind 为 force_provider 的 type(D1);模块属性每次访问现算(PEP 562)。


def __getattr__(name):
    if name == "FORCE_BLOCK_TYPES":
        return reg.force_block_types()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
STATE_NAMES = ("positions", "velocities", "forces")


@dataclass
class Plan:
    n: int
    slot_keys: list = field(default_factory=list)      # 槽号 → key
    slot_nbytes: list = field(default_factory=list)
    slot_host: dict = field(default_factory=dict)      # 槽号 → 初值(numpy)
    boot: list = field(default_factory=list)           # [(op_id, KCLaunch)]
    step: list = field(default_factory=list)           # [(op_id, KCLaunch)]
    swaps: list = field(default_factory=list)          # [(slot_t, slot_t1)]
    records: list = field(default_factory=list)        # [(instance, slot)]
    slot_view: dict = field(default_factory=dict)      # 槽号 → (父槽号, 字节偏移);视图不单独分配
    fused: dict = field(default_factory=dict)          # 融合组号 → {members, types, symbol}(V1-3)
    boot_sub: dict = field(default_factory=dict)       # boot 落位换槽 @t+1 → @t
    fused_outputs: dict = field(default_factory=dict)  # 融合组号 → 成员输出实例(trace 对账)

    def view(self, key, parent, offset, nbytes):
        """父槽内的偏移视图(ABI 5:energy partial 连续块;一个实例仍是一个槽)。"""
        s = self.slot(key, nbytes)
        self.slot_view[s] = (parent, int(offset))
        return s

    def slot(self, key, nbytes, host=None):
        if key in self.slot_keys:
            return self.slot_keys.index(key)
        self.slot_keys.append(key)
        self.slot_nbytes.append(int(nbytes))
        if host is not None:
            self.slot_host[len(self.slot_keys) - 1] = np.ascontiguousarray(host)
        return len(self.slot_keys) - 1

    def key_slot(self, key):
        return self.slot_keys.index(key)


def _launch(op, slots=(), ints=(), dbls=()):
    L = bt.KCLaunch()
    L.op = bt.OPCODES[op]
    for i in range(12):
        L.slots[i] = -1
    for i, s in enumerate(slots):
        L.slots[i] = s
    for i, v in enumerate(ints):
        L.ints[i] = int(v)
    for i, v in enumerate(dbls):
        L.dbls[i] = float(v)
    return L


def _table(t, base_dir):
    if "indices" in t:
        return np.asarray(t["indices"], dtype=np.int32)
    return np.load(Path(base_dir) / t["indices_file"]).astype(np.int32)


def lower(ir, spec, masses, positions, velocities, refs=None, base_dir=None,
          fusion_plan=None, torsion_cse=False):
    """refs:{rmsd 算子名: ref[M,3]};缺省从 base_dir/ref_file 读。
    torsion_cse(ABI 13,2026-12-08):dict {融合组 id: bool}(2026-12-16,force_region.export 按 cost model 逐组选)或 bool;True 时,融合的 torsion batch 里有重复二面角就改用共享模板 kc_tpl_torsion_shared
    (几何只算一次;没有重复时照旧 batch)。默认 False(一律 batch,计划与 ABI 12 相同):2080 Ti 实测共享模板在小规模
    (PTP1B C2,20 个成员 / 8 个唯一)比 batch 慢约 25%,成员上百后才更快(experiments/2026-12-08_kc_torsion_cse);
    自动选择要接进 cost model,尚未做。
    fusion_plan:analysis.fusion.propose() 的结果;给出时 accepted 组按 V1-1 模板一次发射
    (V1-3),发射序取组收缩后的拓扑序(analysis.fusion.condensed_order);None = B1 unfused。"""
    sysd = spec["system"]
    n = int(sysd["n_particles"])
    dt = float(spec["integrator"]["dt_ps"])
    plan = Plan(n=n)
    bspec = {b["name"]: b for b in ir["buffers"]}
    nb_state = 8 * 3 * n

    def inst(i):
        name, _ep = bufs.split_instance(i)
        nbytes = 8 * int(np.prod(bspec[name]["shape"]))
        host = None
        if i == "positions@t":
            host = np.asarray(positions, dtype=np.float64)
        elif i == "velocities@t":
            host = np.asarray(velocities, dtype=np.float64)
        return plan.slot(i, nbytes, host)

    box = (plan.slot("static:box", 8 * bt.BOX_DOUBLES, bt.pack_box(sysd["box"]))
           if sysd["pbc"] else -1)
    inv_m = plan.slot("static:inv_mass", 8 * n,
                      1.0 / np.asarray(masses, dtype=np.float64))
    bonds = np.asarray(sysd["topology"]["bonds"], dtype=np.int32).reshape(-1, 2)

    def view(op, mode=None, prefix=None, side="outputs"):
        for v in op[side]:
            if (mode is None or v["mode"] == mode) and \
               (prefix is None or v["instance"].startswith(prefix)):
                return v["instance"]
        raise ValueError(f"{op['id']} 缺 view mode={mode} prefix={prefix}")

    ops = {o["id"]: o for o in ir["operators"]}
    # energy partial:按 energy_reduce 的输入序(= 算子表序)排成一块连续内存,
    # 各 partial 实例的槽是该块的偏移视图(ABI 5;个数不限)
    er = [o for o in ir["operators"] if o["type"] == "energy_reduce"]
    parts_block = -1
    part_index = {}
    if er:
        parts = [v["instance"] for v in er[0]["inputs"]]
        parts_block = plan.slot("static:energy_partials", 8 * max(len(parts), 1))
        for k, pinst in enumerate(parts):
            plan.view(pinst, parts_block, 8 * k, 8)
        part_index = {pinst: k for k, pinst in enumerate(parts)}

    groups = {g["id"]: g for g in (fusion_plan or {}).get("accepted", [])}
    cv_blocks = {}
    for gid, g in groups.items():
        if g["kind"] in ("batch", "cvgroup"):  # 成员 cv record 排成连续块(同 energy partial 块的做法)
            cvb = plan.slot(f"static:{gid}.cv", 8 * len(g["members"]))
            for k, m in enumerate(g["members"]):
                plan.view(view(ops[m], "write", "cv_value."), cvb, 8 * k, 8)
            cv_blocks[gid] = cvb
        plan.fused[gid] = {"members": list(g["members"]), "types": list(g["types"]),
                           "symbol": g["lowering"]}
        plan.fused_outputs[gid] = [v["instance"] for m in g["members"]
                                   for v in ops[m]["outputs"]]
    order = (_fusion.condensed_order(ir, list(groups.values())) if groups
             else ir["topo_order"])

    def lower_group(gid):
        g = groups[gid]
        mem = [ops[m] for m in g["members"]]
        sym = g["lowering"]
        if sym == "kc_tpl_cv_group":  # ABI 16(2026-12-16,P2.1):唯一 CV 节点 + 多个偏置消费者,一次发射
            x = inst(mem[0]["inputs"][0]["instance"])
            frc = inst(view(mem[0], "atomic_add"))
            pidx = [part_index[view(o, "reduce")] for o in mem]
            pk = _tpl.pack_cv_group([o["type"] for o in mem], [o["params"] for o in mem], pidx, list(range(len(mem))),
                                    base_dir, [(refs or {}).get(o["name"]) for o in mem])
            tabs = []
            for o in mem:  # 系数表槽与不分组时同名(table:<名字>),OpenMM 里照样映射到 MOLINKForce 的运行期表
                if o["type"] in _tpl.TABLE_TYPES:
                    coeffs = _tpl.table_coeffs(o["params"], base_dir)
                    tkey = f"table:{o['params']['table']}"
                    if tkey in plan.slot_keys and plan.slot_nbytes[plan.key_slot(tkey)] != coeffs.nbytes:
                        raise ValueError(f"表 {o['params']['table']!r} 被两个表偏置算子用,但系数个数不同")
                    s = plan.slot(tkey, coeffs.nbytes, coeffs)
                    if s not in tabs:
                        tabs.append(s)
            plan.fused[gid].update(cse={"kind": "cv", "requested": pk["requested"], "unique": pk["unique"]},
                                   consumer_dbl_base=pk["consumer_dbl_base"])
            sl = [x, box, plan.slot(f"static:{gid}.ints", pk["ints"].nbytes, pk["ints"]),
                  plan.slot(f"static:{gid}.dbls", pk["dbls"].nbytes, pk["dbls"]),
                  plan.slot(f"scratch:{gid}", 8 * pk["nscr"]), frc, parts_block, cv_blocks[gid]] + tabs
            return _launch(sym, sl, [n, pk["U"], pk["K"]])
        if sym == "kc_tpl_torsion_shared":  # 2026-12-16(P2.3):cost.select 在划分里直接选了共享模板
            x = inst(mem[0]["inputs"][0]["instance"])
            frc = inst(view(mem[0], "atomic_add"))
            pidx = [part_index[view(o, "reduce")] for o in mem]
            prm = [o["params"] for o in mem]
            nuniq = len(_tpl.torsion_groups(prm, base_dir))
            ints, dbls, ng = _tpl.pack_torsion_shared(prm, pidx, list(range(len(mem))), base_dir)
            plan.fused[gid].update(cse={"kind": "torsion", "requested": len(mem), "unique": nuniq})
            return _launch(sym, [x, box, plan.slot(f"static:{gid}.ints", ints.nbytes, ints),
                                 plan.slot(f"static:{gid}.dbls", dbls.nbytes, dbls),
                                 frc, parts_block, cv_blocks[gid]], [n, len(mem), ng])
        if sym in ("kc_tpl_distance_batch", "kc_tpl_contact_batch", "kc_tpl_contact_block",
                   "kc_tpl_torsion_batch"):
            x = inst(mem[0]["inputs"][0]["instance"])
            frc = inst(view(mem[0], "atomic_add"))
            pidx = [part_index[view(o, "reduce")] for o in mem]
            cidx = list(range(len(mem)))
            use_shared = torsion_cse.get(gid, False) if isinstance(torsion_cse, dict) else bool(torsion_cse)
            if sym == "kc_tpl_torsion_batch" and use_shared:  # ABI 13:有重复二面角时共享几何(CSE lowering)
                prm = [o["params"] for o in mem]
                nuniq = len(_tpl.torsion_groups(prm, base_dir))
                if nuniq < len(mem):
                    ints, dbls, ng = _tpl.pack_torsion_shared(prm, pidx, cidx, base_dir)  # ng ≥ nuniq(> 32 成员的组拆开)
                    plan.fused[gid].update(symbol="kc_tpl_torsion_shared",
                                           cse={"kind": "torsion", "requested": len(mem), "unique": nuniq})
                    return _launch("kc_tpl_torsion_shared",
                                   [x, box, plan.slot(f"static:{gid}.ints", ints.nbytes, ints),
                                    plan.slot(f"static:{gid}.dbls", dbls.nbytes, dbls),
                                    frc, parts_block, cv_blocks[gid]], [n, len(mem), ng])
            if sym == "kc_tpl_torsion_batch":  # M-D 第二段(ABI 12)
                ints, dbls = _tpl.pack_torsion([o["params"] for o in mem], pidx, cidx, base_dir)
                return _launch(sym, [x, box, plan.slot(f"static:{gid}.ints", ints.nbytes, ints),
                                     plan.slot(f"static:{gid}.dbls", dbls.nbytes, dbls),
                                     frc, parts_block, cv_blocks[gid]], [n, len(mem)])
            if sym == "kc_tpl_distance_batch":
                ints, dbls = _tpl.pack_distance([o["params"] for o in mem], pidx, cidx)
                return _launch(sym, [x, box, plan.slot(f"static:{gid}.ints", ints.nbytes, ints),
                                     plan.slot(f"static:{gid}.dbls", dbls.nbytes, dbls),
                                     frc, parts_block, cv_blocks[gid]], [n, len(mem)])
            prm = [{**o["params"], "group_a": list(_table(o["params"]["group_a"], base_dir)),
                    "group_b": list(_table(o["params"]["group_b"], base_dir))} for o in mem]
            gidx, ints, dbls, s_tot, max_np = _tpl.pack_contact(prm, pidx, cidx)
            if sym == "kc_tpl_contact_block":  # V1-6:无 s scratch
                return _launch(sym, [x, box, plan.slot(f"static:{gid}.gidx", gidx.nbytes, gidx),
                                     plan.slot(f"static:{gid}.ints", ints.nbytes, ints),
                                     plan.slot(f"static:{gid}.dbls", dbls.nbytes, dbls),
                                     frc, parts_block, cv_blocks[gid]], [n, len(mem)])
            return _launch(sym, [x, box, plan.slot(f"static:{gid}.gidx", gidx.nbytes, gidx),
                                 plan.slot(f"static:{gid}.ints", ints.nbytes, ints),
                                 plan.slot(f"static:{gid}.dbls", dbls.nbytes, dbls),
                                 frc, plan.slot(f"scratch:{gid}", 8 * max(s_tot, 1)),
                                 parts_block, cv_blocks[gid]], [n, len(mem), max_np])
        if sym == "kc_tpl_kick_drift":
            vh_op, vx_op = mem
            return _launch(sym, [inst(vh_op["inputs"][0]["instance"]),
                                 inst(vh_op["inputs"][1]["instance"]), inv_m,
                                 inst(vx_op["inputs"][0]["instance"]),
                                 inst(vh_op["outputs"][0]["instance"]),
                                 inst(vx_op["outputs"][0]["instance"])], [n], [dt])
        raise ValueError(f"融合组 {gid} 的 lowering {sym!r} 执行器不支持")

    for oid in order:
        if oid in groups:
            plan.step.append((oid, lower_group(oid)))
            continue
        op = ops[oid]
        t, p = op["type"], op["params"]
        if t == "force_zero":
            L = _launch(t, [inst(view(op, "zero"))], [n])
        elif t == "harmonic_bond":
            L = _launch(t, [inst(op["inputs"][0]["instance"]), box,
                            plan.slot("static:bonds", bonds.nbytes, bonds),
                            inst(view(op, "atomic_add")),
                            plan.slot(f"scratch:{op['name']}", 8 * len(bonds)),
                            inst(view(op, "reduce"))],
                        [len(bonds), n], [p["k"], p["r0"]])
        elif t == "lj_cutoff":
            ptr, idx = exclusion_csr(n, bonds)
            L = _launch(t, [inst(op["inputs"][0]["instance"]), box,
                            plan.slot("static:excl_ptr", ptr.nbytes, ptr),
                            plan.slot("static:excl_idx", idx.nbytes, idx),
                            inst(view(op, "atomic_add")),
                            plan.slot(f"scratch:{op['name']}", 8 * n),
                            inst(view(op, "reduce"))],
                        [n], [p["epsilon"], p["sigma"], p["cutoff"]])
        elif t == "cv_distance_bias":
            L = _launch(t, [inst(op["inputs"][0]["instance"]), box,
                            inst(view(op, "atomic_add")), inst(view(op, "reduce")),
                            inst(view(op, "write", "cv_value."))],
                        [n, p["i"], p["j"]], [p["k"], p["d0"]])
        elif t == "cv_contact_bias":
            ga, gb = _table(p["group_a"], base_dir), _table(p["group_b"], base_dir)
            L = _launch(t, [inst(op["inputs"][0]["instance"]), box,
                            plan.slot(f"static:{op['name']}.ga", ga.nbytes, ga),
                            plan.slot(f"static:{op['name']}.gb", gb.nbytes, gb),
                            inst(view(op, "atomic_add")),
                            plan.slot(f"scratch:{op['name']}", 8 * len(ga) * len(gb)),
                            inst(view(op, "write", "cv_value.")),
                            inst(view(op, "reduce"))],
                        [len(ga), len(gb), n, p["p"]], [p["r0"], p["k"], p["c0"]])
        elif t == "cv_torsion_bias":  # M-D 第二段(ABI 12)
            a4 = np.asarray(_tpl.torsion_atoms(p, base_dir), dtype=np.int32)
            L = _launch(t, [inst(op["inputs"][0]["instance"]), box,
                            plan.slot(f"static:{op['name']}.atoms", a4.nbytes, a4),
                            inst(view(op, "atomic_add")), inst(view(op, "reduce")),
                            inst(view(op, "write", "cv_value."))],
                        [n, _tpl.TORSION_FUNC[p["func"]], int(p["n"])], _tpl.torsion_dbls(p))
        elif t == "cv_torsion_table_bias":  # ABI 15(可更新表偏置)
            atoms = np.concatenate([_tpl.torsion_atoms(p, base_dir)] +
                                   ([_tpl.torsion_atoms({"atoms": p["atoms2"]}, base_dir)] if "atoms2" in p else []))
            atoms = np.asarray(atoms, dtype=np.int32)
            coeffs = _tpl.table_coeffs(p, base_dir)
            tkey = f"table:{p['table']}"
            if tkey in plan.slot_keys and plan.slot_nbytes[plan.key_slot(tkey)] != coeffs.nbytes:
                raise ValueError(f"表 {p['table']!r} 被两个 cv_torsion_table_bias 用,但系数个数不同")
            L = _launch(t, [inst(op["inputs"][0]["instance"]), box,
                            plan.slot(f"static:{op['name']}.atoms", atoms.nbytes, atoms),
                            plan.slot(f"table:{p['table']}", coeffs.nbytes, coeffs),
                            inst(view(op, "atomic_add")), inst(view(op, "reduce")),
                            inst(view(op, "write", "cv_value."))],
                        [n, len(atoms) // 4, int(p["nx"]), int(p.get("ny", 0))])
        elif t == "cv_table_bias":  # ABI 15(通用表偏置;refs[算子名] 可为 {轴后缀: rmsd 参考坐标})
            ints, dbls, nscr = _tpl.pack_table(p, base_dir, (refs or {}).get(op["name"]))
            coeffs = _tpl.table_coeffs(p, base_dir)
            tkey = f"table:{p['table']}"
            if tkey in plan.slot_keys and plan.slot_nbytes[plan.key_slot(tkey)] != coeffs.nbytes:
                raise ValueError(f"表 {p['table']!r} 被两个表偏置算子用,但系数个数不同")
            L = _launch(t, [inst(op["inputs"][0]["instance"]), box,
                            plan.slot(f"static:{op['name']}.ints", ints.nbytes, ints),
                            plan.slot(f"static:{op['name']}.dbls", dbls.nbytes, dbls),
                            plan.slot(tkey, coeffs.nbytes, coeffs),
                            plan.slot(f"scratch:{op['name']}", 8 * nscr),
                            inst(view(op, "atomic_add")), inst(view(op, "reduce")),
                            inst(view(op, "write", "cv_value."))],
                        [n, int(p["nx"]), int(p.get("ny", 0)), int(p.get("nz", 0))])
        elif t == "cv_bias":  # ABI 15(通用解析偏置)
            ints, dbls, nscr, (fn, ex, kk, at, eps, off) = _tpl.pack_bias(p, base_dir, (refs or {}).get(op["name"]))
            L = _launch(t, [inst(op["inputs"][0]["instance"]), box,
                            plan.slot(f"static:{op['name']}.ints", ints.nbytes, ints),
                            plan.slot(f"static:{op['name']}.dbls", dbls.nbytes, dbls),
                            plan.slot(f"scratch:{op['name']}", 8 * nscr),
                            inst(view(op, "atomic_add")), inst(view(op, "reduce")),
                            inst(view(op, "write", "cv_value."))],
                        [n, fn, ex], [kk, at, eps, off])
        elif t == "cv_rmsd_bias":  # ABI 15
            g = _table(p["group"], base_dir)
            ref = (refs or {}).get(op["name"])
            if ref is None:
                ref = np.load(Path(base_dir) / p["ref_file"])
            ref = np.ascontiguousarray(ref, dtype=np.float64)
            if ref.shape != (len(g), 3):
                raise ValueError(f"cv_rmsd_bias {op['name']}: ref 形状 {ref.shape} ≠ ({len(g)}, 3)")
            L = _launch(t, [inst(op["inputs"][0]["instance"]), box,
                            plan.slot(f"static:{op['name']}.group", g.nbytes, g),
                            plan.slot(f"static:{op['name']}.ref", ref.nbytes, ref),
                            plan.slot(f"scratch:{op['name']}", 8 * 3 * len(g)),
                            inst(view(op, "atomic_add")), inst(view(op, "reduce")),
                            inst(view(op, "write", "cv_value."))],
                        [n, len(g), int(p.get("squared", 0))], [p["k"], p["at"]])
        elif t == "rmsd_observer":
            g = _table(p["group"], base_dir)
            ref = (refs or {}).get(op["name"])
            if ref is None:
                ref = np.load(Path(base_dir) / p["ref_file"])
            ref = np.ascontiguousarray(ref, dtype=np.float64)
            L = _launch(t, [inst(op["inputs"][0]["instance"]),
                            plan.slot(f"static:{op['name']}.group", g.nbytes, g),
                            plan.slot(f"static:{op['name']}.ref", ref.nbytes, ref),
                            inst(view(op, "write", "rmsd."))],
                        [len(g), n])
        elif t in ("vv_v_half", "vv_v_half2"):
            L = _launch(t, [inst(op["inputs"][0]["instance"]),
                            inst(op["inputs"][1]["instance"]), inv_m,
                            inst(op["outputs"][0]["instance"])], [n], [dt])
        elif t == "vv_x":
            L = _launch(t, [inst(op["inputs"][0]["instance"]),
                            inst(op["inputs"][1]["instance"]),
                            inst(op["outputs"][0]["instance"])], [n], [dt])
        elif t == "kinetic_energy":
            L = _launch(t, [inst(op["inputs"][0]["instance"]),
                            plan.slot("static:mass", 8 * n,
                                      np.asarray(masses, dtype=np.float64)),
                            plan.slot(f"scratch:{op['name']}", 8 * n),
                            inst(op["outputs"][0]["instance"])], [n])
        elif t == "energy_reduce":
            L = _launch(t, [inst(op["outputs"][0]["instance"]), parts_block],
                        [len(op["inputs"])])
        else:
            raise ValueError(f"执行器不支持 type {t!r}")
        plan.step.append((oid, L))

    # 携带输入必须有槽(即使计划内无人读,如 forces@t 只被 vv_v_half 读)
    for name in STATE_NAMES:
        inst(f"{name}@t")
        inst(f"{name}@t+1")
    # boot:力块落位 @t+1 → @t
    sub = {plan.key_slot("positions@t+1"): plan.key_slot("positions@t"),
           plan.key_slot("forces@t+1"): plan.key_slot("forces@t")}
    plan.boot_sub = sub
    for oid, L in plan.step:
        types = plan.fused[oid]["types"] if oid in plan.fused else [ops[oid]["type"]]
        if all(t in reg.force_block_types() for t in types):
            B = bt.KCLaunch.from_buffer_copy(L)
            for i in range(12):
                B.slots[i] = sub.get(L.slots[i], L.slots[i])
            plan.boot.append((oid, B))
    plan.swaps = [(plan.key_slot(f"{s}@t"), plan.key_slot(f"{s}@t+1")) for s in STATE_NAMES]
    plan.records = sorted(
        (i, plan.key_slot(i)) for i in plan.slot_keys
        if "@" in i and bspec[bufs.split_instance(i)[0]]["lifetime_class"]
        == bufs.LIFETIME_HOST_VISIBLE)
    assert nb_state == plan.slot_nbytes[plan.key_slot("positions@t")]
    return plan


_OP_NAME = {v: k for k, v in bt.OPCODES.items()}


def kernels_per_step(plan):
    """计划每步实际起的 kernel 数(按发射记录的 op 码查 binding_table 的两张表)。
    V1-4:graph 模式下与捕获到的 graph 节点数核对(捕获是否漏/多了发射)。"""
    tot = 0
    for _oid, L in plan.step:
        name = _OP_NAME[L.op]
        tot += (bt.KERNELS_PER_FUSED if name in bt.KERNELS_PER_FUSED
                else bt.KERNELS_PER_LAUNCH)[name]
    return tot


class MemoryPlanError(RuntimeError):
    """内存计划没通过 lowering.memory.verify(R-02 arena 版)。"""

    def __init__(self, diags):
        super().__init__("; ".join(f"{x.code} {x.pointer}: {x.message}" for x in diags))
        self.diagnostics = diags


def _free_bytes(lib):
    f, t = C.c_size_t(), C.c_size_t()
    lib.call("kc_mem_info", C.byref(f), C.byref(t))
    return f.value


def run(lib, plan, nsteps, record_every=1, trace_steps=0, extra_records=(), graph=None,
        memory_plan=False, mplan_override=None):
    """extra_records:额外批量拷回的 IR 实例(如 energy_partial_op<k>@t+1;身份变换 gate 用)。
    graph(V1-4):None = 普通发射;"instantiate" = CUDA Graph,每个槽对换相位各实例化一个 exec;
    "update" = 单个 exec,相位切换时 cudaGraphExecUpdate。graph 模式不记逐 kernel timeline
    (trace_steps 被忽略,timeline_ms 返回 None)。
    memory_plan(V1-5):True = 按 lowering.memory.plan_memory 一次分配 arena,父槽按偏移落位(复核
    verify() 不通过即 MemoryPlanError,不运行);False = 每个父槽单独 cudaMalloc(B1–B4)。
    mplan_override:直接给一份内存计划(负向测试注入用;同样先过 verify)。"""
    gmode = bt.GRAPH_MODES[graph]
    ns = len(plan.slot_keys)
    ptrs = [None] * ns
    owned = []  # 实际分配的指针(视图不在内)
    recs = list(plan.records) + [(i, plan.key_slot(i)) for i in extra_records]
    mplan = None
    if memory_plan or mplan_override is not None:
        host_reads = [s_ for _, s_ in recs]
        mplan = mplan_override or _mem.plan_memory(plan, host_reads)
        diags = _mem.verify(plan, mplan, host_reads)
        if diags:
            raise MemoryPlanError(diags)
    try:
        free0 = _free_bytes(lib)
        if mplan is not None:  # 一块 arena;先整体清零,再上传初值(有初值的槽两阶段都从 -1 存活,互不共址)
            base = C.c_void_p()
            lib.call("kc_malloc", C.byref(base), max(mplan["arena_bytes"], 8))
            owned.append(base.value)
            lib.call("kc_memset0", base, max(mplan["arena_bytes"], 8))
            for i, off in mplan["offsets"].items():
                ptrs[i] = base.value + off
            for i, host in plan.slot_host.items():
                lib.call("kc_h2d", C.c_void_p(ptrs[i]), host.ctypes.data, host.nbytes)
        else:
            for i, nbytes in enumerate(plan.slot_nbytes):
                if i in plan.slot_view:
                    continue
                p = C.c_void_p()
                lib.call("kc_malloc", C.byref(p), max(nbytes, 8))
                ptrs[i] = p.value
                owned.append(p.value)
                host = plan.slot_host.get(i)
                if host is not None:
                    lib.call("kc_h2d", p, host.ctypes.data, host.nbytes)
                else:
                    lib.call("kc_memset0", p, max(nbytes, 8))
        free1 = _free_bytes(lib)
        for i, (parent, off) in plan.slot_view.items():
            ptrs[i] = ptrs[parent] + off
        slots = (C.c_void_p * ns)(*ptrs)
        boot = (bt.KCLaunch * max(len(plan.boot), 1))(*[L for _, L in plan.boot])
        step = (bt.KCLaunch * len(plan.step))(*[L for _, L in plan.step])
        swaps = np.asarray(plan.swaps, dtype=np.int32).ravel()
        rec_slots = np.asarray([s for _, s in recs] or [0], dtype=np.int32)
        nrec = len(recs)
        nrows = nsteps // record_every
        rec_out = np.zeros((max(nrows, 1), max(nrec, 1)), dtype=np.float64)
        launch_counts = np.zeros(len(plan.step), dtype=np.int64)
        slot_writes = np.zeros(ns, dtype=np.int64)
        timeline = np.zeros((max(trace_steps, 1), len(plan.step), 2), dtype=np.float32)
        sync_count = C.c_long(0)
        wall = np.zeros(max(nsteps, 1), dtype=np.float64)
        ginfo = np.zeros(8, dtype=np.float64)
        if gmode:
            trace_steps = 0
        lib.call("kc_exec_run", slots, ns, boot, len(plan.boot), step, len(plan.step),
                 swaps.ctypes.data, len(plan.swaps), nsteps, record_every,
                 rec_slots.ctypes.data, nrec, rec_out.ctypes.data,
                 launch_counts.ctypes.data, slot_writes.ctypes.data, trace_steps,
                 timeline.ctypes.data if trace_steps > 0 else None, C.byref(sync_count),
                 wall.ctypes.data, gmode, ginfo.ctypes.data)
        _reconcile_fused_writes(plan, launch_counts, slot_writes)
        final = {}
        for name in STATE_NAMES:
            a = np.empty((plan.n, 3), dtype=np.float64)
            lib.call("kc_d2h", a.ctypes.data, C.c_void_p(slots[plan.key_slot(f"{name}@t")]),
                     a.nbytes)
            final[name] = a
        return {
            "records": {inst: rec_out[:nrows, k].copy()
                        for k, (inst, _s) in enumerate(recs)},
            "final": final,
            "trace": {
                "launch_counts": {oid: int(c) for (oid, _), c in zip(plan.step, launch_counts)},
                "slot_writes": {plan.slot_keys[i]: int(c) for i, c in enumerate(slot_writes)},
                "sync_count": int(sync_count.value),
                "timeline_ms": timeline[:trace_steps].copy() if trace_steps > 0 else None,
                "step_ops": [oid for oid, _ in plan.step],
                "boot_ops": [oid for oid, _ in plan.boot],
                "step_wall_ms": wall[:nsteps].copy(),   # 执行层(含时间),06 §0
                "kernels_per_step": kernels_per_step(plan),
                "memory": {
                    "planned": mplan is not None,
                    "allocated_bytes": int(mplan["arena_bytes"] if mplan else sum(
                        max(nb, 8) for i, nb in enumerate(plan.slot_nbytes)
                        if i not in plan.slot_view)),
                    "allocations": 1 if mplan else ns - len(plan.slot_view),
                    "merged": mplan["merged"] if mplan else [],
                    "measured_free_delta_bytes": int(free0 - free1),  # cudaMemGetInfo 差,驱动页粒度
                },
                "graph": None if not gmode else {
                    "mode": graph, "phases": int(ginfo[1]),
                    "nodes_per_graph": [int(ginfo[2]), int(ginfo[3])],
                    "capture_ms": float(ginfo[4]), "instantiate_ms": float(ginfo[5]),
                    "updates": int(ginfo[6]), "update_ms": float(ginfo[7]),
                },
            },
        }
    finally:
        for p in owned:
            lib.call("kc_free", C.c_void_p(p))


def _reconcile_fused_writes(plan, launch_counts, slot_writes):
    """融合组的写次数按 IR 成员输出展开(V1-3)。

    C 侧对融合发射只按发射级写槽计数(forces 一次、parts / cv 父块各一次,
    executor.cu out_slots);IR 的期望是每个成员各写一次自己的输出实例。这里对每次融合发射
    补上差值:期望(成员输出实例的槽,boot 时按落位换槽)− C 已记的槽,只改 IR 实例槽
    (key 含 "@");静态父块不参与 trace 对账。
    """
    from collections import Counter
    if not plan.fused:
        return
    out_inst = plan.fused_outputs  # 组号 → [成员输出实例 key …]
    def apply(label, L, execs, sub):
        exp = Counter(sub.get(plan.key_slot(k), plan.key_slot(k)) for k in out_inst[label])
        got = Counter(L.slots[p] for p in bt.FUSED_OUT_POS[L.op])
        for s_, c in (exp - got).items():
            if "@" in plan.slot_keys[s_]:
                slot_writes[s_] += c * execs
        for s_, c in (got - exp).items():
            if "@" in plan.slot_keys[s_]:
                slot_writes[s_] -= c * execs
    for i, (label, L) in enumerate(plan.step):
        if label in plan.fused:
            apply(label, L, int(launch_counts[i]), {})
    for label, B in plan.boot:
        if label in plan.fused:
            apply(label, B, 1, plan.boot_sub)
