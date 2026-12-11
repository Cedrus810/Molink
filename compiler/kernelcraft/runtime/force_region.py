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


def export(spec, base_dir=None, refs=None, fuse=True, fusion_constraints=None, cost_consts=None,
           globals_map=None, alternatives=None, module_overhead_us=0.0, torsion_cse=False):
    """spec:完整 step spec(含 integrator;dt 与质量只用于让 lower() 走通,不进力区域计划)。
    globals_map:{"<算子名>.<参数>": "<Context 全局参数名>"};被绑定的参数每次力评估取全局参数的当前值
    (setParameter 下一次力评估生效,docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md §3.3)。只支持 cv_distance_bias 的 k / d0、
    cv_contact_bias 的 r0 / k / c0。spec 里的值作为默认值记进计划。
    alternatives / module_overhead_us(D4):给了 alternatives(且有 cost_consts)时,计划解释里加 backend_choice:
    KERNELCRAFT 融合 / 不融合 / 备选后端三方的预测与选择(cost.choose_backend)。导出本身不因选择而改变。"""
    n = int(spec["system"]["n_particles"])
    ir = build_step_ir(spec)
    fplan = fusion.propose(ir, fusion_constraints) if fuse else None
    if fplan is not None and cost_consts is not None:
        from ..analysis import cost
        fplan = cost.select(ir, fplan, cost.Model(cost_consts), base_dir=base_dir,
                            constraints=fusion_constraints)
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
    from ..analysis import cse
    rep = cse.report(ir, spec["system"]["pbc"], base_dir, types=reg.force_block_types())
    if rep["duplicated"]:  # D3:只在有重复共享项时写进计划解释
        lowered = {gid: d["cse"] for gid, d in plan.fused.items() if "cse" in d}
        if lowered:  # ABI 13(2026-12-08):哪些共享项真的在发射里只算一次了(其余种类仍只报告)
            rep = {**rep, "lowered": dict(sorted(lowered.items()))}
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
            params.append({"kind": "static", "slot": slot, "index": stride * pos + off, "global": gi,
                           "default": default, "param": qual})
        else:
            params.append({"kind": "launch", "launch": label_of[o["id"]],
                           "index": lay[0], "global": gi, "default": default,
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
      params <P>           每行:<launch|static> <发射号或槽号> <下标> <全局参数号>
      explain <K>          可选(D5):K 行说明(后端选择 / 自跑 benchmark 的结果),模块 create 时打印到 stderr;
                           region 里有 "explain_lines" 才写。旧模块读到 params 就停,不受影响。"""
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
                if d["role"] == "static":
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


def run(lib, region, positions, box=None):
    """在默认流上执行一次力区域计划(ctypes;测试与对照用),返回 (forces[N,3], energy)。"""
    pr = Prepared(lib, region)
    try:
        pr.set_inputs(positions, box)
        pr.launch()
        lib.call("kc_sync")
        return pr.fetch()
    finally:
        pr.close()


def register_commit_check(module_path):
    """把 libkernelcraft_module.so 的 molink_kc_check_device_error 登记为 MOLINK runtime 的提交前检查
    (molink.runtime.commit_checks;2026-12-09,同 molink.jaxmlp.force.register_overflow_check)。

    模块每步把 KERNELCRAFT 设备守卫标志(越界索引等失败输入)异步拷回,下一次力评估时报错;登记之后,SegmentRunner /
    `molink run` 在写输出和 checkpoint 之前还会同步检查一次,出错那一段不提交。同一路径的 .so 在进程里只装一次,这里
    ctypes 打开的就是 MOLINKForce 插件用的那一份。旧版模块(ABI 13 及以前)没有这个函数:只提示一次,照旧运行。"""
    import os

    from molink.runtime import commit_checks
    path = os.path.abspath(module_path)
    key = ("kernelcraft_device_error", path)
    if key in commit_checks.registered():
        return
    lib = C.CDLL(path)
    fn = getattr(lib, "molink_kc_check_device_error", None)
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
