"""P1 语义校验(05 §5.1 KC-P1xx)。

分工:schema 子集(P0,api.schema_check)管结构;本模块管值语法与语义。
效应/单位/合法接线以 api.operators_registry 为准(SS-2);计划携带输入
合法集 = {(positions, t), (forces, t)}(05 §2;forces 的溯源归 R-06,批次 2)。

P113 文件检查只在 check_files=True 时执行:examples 等场景允许"结构有效但
二进制状态未生成"(03 批次 3 的 workload 生成物)。
"""
from __future__ import annotations

import re
from pathlib import Path

from ..api import npylite
from ..api import operators_registry as reg
from ..api.diagnostics import d

_EPOCH_RE = re.compile(r"^(t|t\+1)$")


def _parse_epoch(raw):
    """spec 的 view 是分离字段(buffer / epoch / mode);epoch 字段仅允许
    "t" / "t+1"(05 §2)。非法 → None(KC-P104)。实例记法 <buffer>@<epoch>
    属 IR/文档层,由调用方用 buffer+epoch 组合。"""
    if isinstance(raw, str) and _EPOCH_RE.match(raw):
        return raw
    return None


def validate_spec(spec, base_dir=".", check_files=False):
    """返回 KC-P1xx Diagnostic 列表(已排序去重)。"""
    out = []
    if not isinstance(spec, dict):
        return [d("KC-P003", "", "spec 顶层必须是对象")]
    system = spec.get("system") or {}
    contract = spec.get("contract") or {}
    ops = spec.get("operators") or []
    n = system.get("n_particles") if isinstance(system.get("n_particles"), int) else None
    pbc = system.get("pbc")
    box = system.get("box")

    # ---- 全局语义 ----
    if contract.get("units") != reg.UNITS_ALLOWED:  # P105
        out.append(d("KC-P105", "/contract/units",
                     f"V0 单位系必须恰为 {reg.UNITS_ALLOWED}(02 §5:绝不混用)"))
    policy = (contract.get("precision") or {}).get("policy")
    if policy == "mixed":  # P110
        out.append(d("KC-P110", "/contract/precision/policy",
                     "mixed 精度 V0 首版未启用(启用后删除本检查,05 §5.1)"))
    if (spec.get("integrator") or {}).get("type") != "velocity_verlet":  # P111
        out.append(d("KC-P111", "/integrator/type",
                     "V0 唯一允许的 integrator.type 是 velocity_verlet"))

    declared = contract.get("operators_declared")
    names = [o.get("name") for o in ops
             if isinstance(o, dict) and isinstance(o.get("name"), str)]
    if isinstance(declared, list):  # P109 双向
        dset, aset = set(declared), set(names)
        if dset != aset:
            out.append(d("KC-P109", "/contract/operators_declared",
                         f"声明与实际不一致:多报 {sorted(dset - aset)},漏报 {sorted(aset - dset)}"))

    # 拓扑键索引(P108)
    bonds = (system.get("topology") or {}).get("bonds")
    if isinstance(bonds, list) and n is not None:
        for k, b in enumerate(bonds):
            bptr = f"/system/topology/bonds/{k}"
            if (not isinstance(b, list) or len(b) != 2
                    or any(not isinstance(x, int) or isinstance(x, bool) for x in b)):
                out.append(d("KC-P108", bptr, "键必须为两个整数 [i, j]"))
                continue
            i, j = b
            if i == j:
                out.append(d("KC-P108", bptr, f"键两端相同:{b}"))
            elif not (0 <= i < n and 0 <= j < n):
                out.append(d("KC-P108", bptr, f"键索引 {b} 越界(应 0..{n - 1})"))

    # ---- 每算子 ----
    seen = set()
    producers = set()
    parsed_views = []  # (idx, sect, i, buf, ep)
    for idx, op in enumerate(ops):
        if not isinstance(op, dict):
            continue
        ptr = f"/operators/{idx}"
        otype = op.get("type")
        entry = reg.OPERATORS.get(otype) if isinstance(otype, str) else None
        if entry is None:  # P101
            out.append(d("KC-P101", f"{ptr}/type",
                         f"未知算子 type {otype!r}(05 §3 清单外)"))
            continue
        name = op.get("name")
        if isinstance(name, str):
            if name in seen:  # P102
                out.append(d("KC-P102", f"{ptr}/name", f"算子 name {name!r} 重复"))
            seen.add(name)
        if entry["elaborated_only"] or op.get("kind") == "integrate":  # P112
            out.append(d("KC-P112", ptr,
                         f"type {otype!r}/kind 'integrate' 仅由前端 elaboration 生成"
                         "(SS-3/SS-4);用户 spec 不手写积分阶段与 force_zero"))
        if op.get("kind") != entry["kind"]:  # P115(kind)
            out.append(d("KC-P115", f"{ptr}/kind",
                         f"type {otype!r} 的 kind 应为 {entry['kind']!r},"
                         f"实际 {op.get('kind')!r}"))

        got_in, got_out = set(), set()
        for sect in ("inputs", "outputs"):
            arr = op.get(sect) or []
            for i, v in enumerate(arr):
                if not isinstance(v, dict):
                    continue
                vptr = f"{ptr}/{sect}/{i}"
                ep = _parse_epoch(v.get("epoch"))
                if ep is None:  # P104
                    out.append(d("KC-P104", f"{vptr}/epoch",
                                 f"epoch 字段非法:{v.get('epoch')!r}"
                                 "(V0 仅允许 \"t\"/\"t+1\";实例记法 <buffer>@<epoch> "
                                 "属 IR/文档层,不进 spec)"))
                    continue
                buf = v.get("buffer")
                if not isinstance(buf, str):
                    continue  # 类型问题已由 P0 报告
                if buf not in reg.BUFFER_UNIVERSE:  # P114
                    out.append(d("KC-P114", f"{vptr}/buffer",
                                 f"buffer {buf!r} 不在推导目录 "
                                 f"{sorted(reg.BUFFER_UNIVERSE)} 内"))
                    continue
                parsed_views.append((idx, sect, i, buf, ep))
                if sect == "inputs":
                    got_in.add((buf, ep))
                else:
                    got_out.add((buf, ep, v.get("mode")))
                    producers.add((buf, ep))

        want_in = set(entry["inputs"])  # (buffer, epoch)
        if got_in != want_in:  # P115(输入接线)
            out.append(d("KC-P115", f"{ptr}/inputs",
                         f"输入接线与注册表不符:实际 {sorted(got_in)},应为 {sorted(want_in)}"))
        want_out = set(entry["outputs"])  # (buffer, epoch, mode)
        if got_out != want_out:  # P115(输出接线)
            out.append(d("KC-P115", f"{ptr}/outputs",
                         f"输出接线与注册表不符:实际 {sorted(got_out)},应为 {sorted(want_out)}"))

        _check_params(op, entry, ptr, out, n=n, pbc=pbc, box=box)

    # ---- P103(需全量 producers 后判定)----
    for idx, sect, i, buf, ep in parsed_views:
        if sect != "inputs":
            continue
        if (buf, ep) in producers or (buf, ep) in reg.CARRIED_IN:
            continue
        out.append(d("KC-P103", f"/operators/{idx}/inputs/{i}/epoch",
                     f"读 {buf}@{ep} 无产生方,且不属携带输入合法集 "
                     f"{sorted(reg.CARRIED_IN)}"))

    if check_files:
        _check_files(spec, Path(base_dir), out)
    return out


# ---------------------------------------------------------------------------
# params / 索引表 / 外部文件
# ---------------------------------------------------------------------------

def _check_params(op, entry, ptr, out, n, pbc, box):
    params = op.get("params") or {}
    otype = op.get("type")
    for key, (ptype, pred) in entry["params"].items():
        vptr = f"{ptr}/params/{key}"
        if key not in params:
            if key in entry.get("optional", ()):  # 2026-12-15:可选参数(cv_torsion_table_bias)
                continue
            out.append(d("KC-P106", vptr, f"缺参数 {key!r}"))
            continue
        v = params[key]
        if ptype == "float":
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                out.append(d("KC-P106", vptr, f"{key} 应为 number,实际 {v!r}"))
                continue
        elif ptype == "int":
            if not isinstance(v, int) or isinstance(v, bool):
                out.append(d("KC-P106", vptr, f"{key} 应为 integer,实际 {v!r}"))
                continue
            if key in ("i", "j") and n is not None and not 0 <= v < n:  # P108
                out.append(d("KC-P108", vptr, f"{key}={v} 越界(应 0..{n - 1})"))
                continue
        elif ptype == "table":
            _check_table(v, vptr, out, n)
            continue
        elif ptype == "str":
            if not isinstance(v, str) or not v:
                out.append(d("KC-P106", vptr, f"{key} 应为非空字符串,实际 {v!r}"))
                continue
        if pred is not None and not pred(v):  # P106
            out.append(d("KC-P106", vptr, f"{key}={v!r} 越域"))

    extra = set(params) - set(entry["params"])
    if extra:  # P106(未知参数;params 在 schema 层是自由对象)
        out.append(d("KC-P106", f"{ptr}/params",
                     f"type {otype!r} 的未知参数 {sorted(extra)}"))

    if pbc and isinstance(box, list) and entry["cutoff_box"]:  # P107
        c = params.get("cutoff")
        if (isinstance(c, (int, float)) and not isinstance(c, bool)
                and c > min(box) / 2):
            out.append(d("KC-P107", f"{ptr}/params/cutoff",
                         f"cutoff {c} nm 超过盒半边长 {min(box) / 2:.6g} nm"))

    if otype == "cv_distance_bias":  # P108(i != j)
        i, j = params.get("i"), params.get("j")
        if isinstance(i, int) and isinstance(j, int) and i == j:
            out.append(d("KC-P108", f"{ptr}/params/j",
                         "cv_distance_bias 的 i 与 j 不得相同"))

    if otype in ("cv_torsion_bias", "cv_torsion_table_bias"):  # P108(4 个互不相同的原子;M-D 第二段)
        for key in ("atoms", "atoms2"):
            at = params.get(key)
            idx = at.get("indices") if isinstance(at, dict) else None
            if isinstance(idx, list) and (len(idx) != 4 or len(set(idx)) != 4):
                out.append(d("KC-P108", f"{ptr}/params/{key}",
                             f"{otype} 的 {key} 需要 4 个互不相同的原子,实际 {idx!r}"))

    if otype == "cv_table_bias":  # 2026-12-15:通用表偏置
        for sfx, nk in (("2", "ny"), ("3", "nz")):
            grp = ("kind" + sfx, "atoms" + sfx, "lo" + sfx, "hi" + sfx, nk)
            given = [k in params for k in grp]
            if any(given) and not all(given):
                out.append(d("KC-P106", f"{ptr}/params", f"cv_table_bias:第 {sfx} 轴要同时给 {list(grp)},或都不给"))
        if "kind3" in params and "kind2" not in params:
            out.append(d("KC-P106", f"{ptr}/params", "cv_table_bias:有第 3 轴就要有第 2 轴"))
        for sfx in ("", "2", "3"):
            kind, at = params.get("kind" + sfx), params.get("atoms" + sfx)
            idx = at.get("indices") if isinstance(at, dict) else None
            need = {"torsion": 4, "distance": 2, "angle": 3}.get(kind)
            if kind == "rmsd" and "ref_file" + sfx not in params:
                out.append(d("KC-P106", f"{ptr}/params", f"cv_table_bias:rmsd 轴要给 ref_file{sfx}"))
            if kind in ("path_s", "path_z") and not all(k + sfx in params for k in ("frames_file", "lambda")):
                out.append(d("KC-P106", f"{ptr}/params", f"cv_table_bias:{kind} 轴要给 frames_file{sfx}、lambda{sfx}"))
            if kind == "com_distance" and "atoms_b" + sfx not in params:
                out.append(d("KC-P106", f"{ptr}/params", f"cv_table_bias:com_distance 轴要给 atoms_b{sfx}"))
            if kind == "coordination" and not all(k + sfx in params for k in ("atoms_b", "r0", "p")):
                out.append(d("KC-P106", f"{ptr}/params", f"cv_table_bias:coordination 轴要给 atoms_b{sfx}、r0{sfx}、p{sfx}"))
            if need and isinstance(idx, list) and (len(idx) != need or len(set(idx)) != need):
                out.append(d("KC-P108", f"{ptr}/params/atoms{sfx}",
                             f"cv_table_bias 的 {kind} 轴需要 {need} 个互不相同的原子,实际 {idx!r}"))
            lo, hi = params.get("lo" + sfx), params.get("hi" + sfx)
            if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and not lo < hi:
                out.append(d("KC-P106", f"{ptr}/params/hi{sfx}", f"网格要 lo{sfx} < hi{sfx},实际 [{lo}, {hi}]"))
        if params.get("periodic") == 1:
            if any(params.get(k) in ("distance", "angle", "rmsd", "coordination", "path_s", "path_z", "com_distance",
                                   "gyration")
                   for k in ("kind", "kind2", "kind3")):
                out.append(d("KC-P106", f"{ptr}/params/periodic", "周期表只允许二面角轴(距离、角度、RMSD、配位数不是周期量)"))
            if any(isinstance(params.get(k), int) and params.get(k) < 3 for k in ("nx", "ny", "nz")):
                out.append(d("KC-P106", f"{ptr}/params", "周期表每轴至少 3 个节点(OpenMM 的要求)"))

    if otype == "cv_bias":  # 2026-12-16:通用解析偏置
        kind, at = params.get("kind"), params.get("atoms")
        idx = at.get("indices") if isinstance(at, dict) else None
        need = {"torsion": 4, "distance": 2, "angle": 3}.get(kind)
        if need and isinstance(idx, list) and (len(idx) != need or len(set(idx)) != need):
            out.append(d("KC-P108", f"{ptr}/params/atoms", f"cv_bias 的 {kind} 需要 {need} 个互不相同的原子,实际 {idx!r}"))
        req = {"rmsd": ("ref_file",), "coordination": ("atoms_b", "r0", "p"), "path_s": ("frames_file", "lambda"),
               "path_z": ("frames_file", "lambda"), "com_distance": ("atoms_b",)}.get(kind, ())
        if not all(k in params for k in req):
            out.append(d("KC-P106", f"{ptr}/params", f"cv_bias:{kind} 要给 {list(req)}"))

    if otype == "cv_torsion_table_bias" and ("atoms2" in params) != ("ny" in params):  # 2D 表:atoms2 与 ny 同时给
        out.append(d("KC-P106", f"{ptr}/params", "cv_torsion_table_bias:2D 表要同时给 atoms2 和 ny,1D 表两者都不给"))


def _check_table(v, vptr, out, n):
    """索引表:{"indices": [...]} 或 {"indices_file": 相对路径}(文件归 P113)。"""
    if not isinstance(v, dict):
        out.append(d("KC-P106", vptr,
                     "索引表须为 {indices: [...]} 或 {indices_file: 路径}"))
        return
    extra = set(v) - {"indices", "indices_file"}
    if extra:
        out.append(d("KC-P106", vptr, f"索引表的未知键 {sorted(extra)}"))
    if "indices" in v:
        idx = v["indices"]
        if not isinstance(idx, list) or not idx:
            out.append(d("KC-P106", f"{vptr}/indices", "indices 须为非空整数列表"))
            return
        seen = set()
        for k, x in enumerate(idx):
            if not isinstance(x, int) or isinstance(x, bool) or (
                    n is not None and not 0 <= x < n):
                out.append(d("KC-P108", f"{vptr}/indices/{k}",
                             f"索引 {x!r} 非法或越界(应 0..{None if n is None else n - 1})"))
            elif x in seen:
                out.append(d("KC-P108", f"{vptr}/indices/{k}", f"索引 {x} 重复"))
            else:
                seen.add(x)
    elif "indices_file" not in v:
        out.append(d("KC-P106", vptr, "索引表须含 indices 或 indices_file"))


def _check_files(spec, base, out):
    """P113:文件存在、可读、dtype/形状/内容范围。路径相对 spec 文件目录。"""
    system = spec.get("system") or {}
    n = system.get("n_particles") if isinstance(system.get("n_particles"), int) else None

    m = (system.get("masses") or {}).get("file")
    if isinstance(m, str):
        _check_npy(base / m, "/system/masses/file", out,
                   expect_dtype="<f8", expect_shape=(n,) if n else None, what="masses")

    st = (system.get("initial_state") or {}).get("file")
    if isinstance(st, str):
        _check_state(base / st, "/system/initial_state/file", out, n)

    for idx, op in enumerate(spec.get("operators") or []):
        if not isinstance(op, dict):
            continue
        params = op.get("params") or {}
        group_len = None
        for key in ("group_a", "group_b", "group"):
            t = params.get(key)
            if isinstance(t, dict) and isinstance(t.get("indices_file"), str):
                gl = _check_index_file(base / t["indices_file"],
                                       f"/operators/{idx}/params/{key}/indices_file",
                                       out, n)
                if key == "group" and gl is not None:
                    group_len = gl
        rf = params.get("ref_file")
        if isinstance(rf, str):
            _check_npy(base / rf, f"/operators/{idx}/params/ref_file", out,
                       expect_dtype="<f8",
                       expect_shape=(group_len, 3) if group_len else None,
                       what="ref_file")


def _check_npy(path, ptr, out, expect_dtype, expect_shape, what):
    try:
        data = path.read_bytes()
    except OSError as e:
        out.append(d("KC-P113", ptr, f"{what} 文件不可读:{e}"))
        return None
    try:
        descr, shape, _off = npylite.read_npy_header(data)
    except Exception as e:  # noqa: BLE001(第三方文件,任何坏头都归 P113)
        out.append(d("KC-P113", ptr, f"{what} 不是合法 .npy:{e}"))
        return None
    if descr != expect_dtype:
        out.append(d("KC-P113", ptr, f"{what} dtype 应为 {expect_dtype},实际 {descr}"))
    if expect_shape is not None and tuple(shape) != tuple(expect_shape):
        out.append(d("KC-P113", ptr,
                     f"{what} 形状应为 {tuple(expect_shape)},实际 {tuple(shape)}"))
    return shape


def _check_index_file(path, ptr, out, n):
    shape = _check_npy(path, ptr, out, "<i8", None, "索引表")
    if shape is None:
        return None
    if len(shape) != 1:
        out.append(d("KC-P113", ptr, f"索引表须为一维,实际 {tuple(shape)}"))
        return None
    try:
        vals = npylite.read_i8(path.read_bytes())
    except Exception as e:  # noqa: BLE001
        out.append(d("KC-P113", ptr, f"索引表数据不可读:{e}"))
        return None
    if not vals:
        out.append(d("KC-P108", ptr, "索引表为空"))
    if n is not None:
        for x in vals:
            if not 0 <= x < n:
                out.append(d("KC-P108", ptr, f"索引 {x} 越界(应 0..{n - 1})"))
                break
    if len(set(vals)) != len(vals):
        out.append(d("KC-P108", ptr, "索引表含重复项"))
    return len(vals)


def _check_state(path, ptr, out, n):
    try:
        data = path.read_bytes()
    except OSError as e:
        out.append(d("KC-P113", ptr, f"initial_state 不可读:{e}"))
        return
    for member, expect in (("positions", (n, 3)), ("velocities", (n, 3))):
        try:
            descr, shape, _off = npylite.read_npz_member(data, member)
        except Exception as e:  # noqa: BLE001
            out.append(d("KC-P113", ptr, f"npz 缺成员或损坏:{member}({e})"))
            continue
        if descr != "<f8":
            out.append(d("KC-P113", ptr, f"{member} dtype 应为 <f8,实际 {descr}"))
        if n is not None and tuple(shape) != tuple(expect):
            out.append(d("KC-P113", ptr,
                         f"{member} 形状应为 {tuple(expect)},实际 {tuple(shape)}"))
