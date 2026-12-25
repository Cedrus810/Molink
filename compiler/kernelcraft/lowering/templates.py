"""V1-1 预编译模板实例化的 lowering 表与描述符打包(docs/KERNELCRAFT_V1_PLAN_DRAFT.md §4)。

- INSTANTIATIONS:已预编译进 .so 的组合 → C 符号;与库内 kc_tpl_instantiations() 一致。
- lookup(kind, key):命中返回符号;未命中返回 None,调用方回退到 B1 unfused kernel
  (RFC V1"全量 fallback")。
- pack_distance / pack_contact:把同 type 的一组算子打包成设备端描述符表(布局见
  backends/cuda/kernels/templates.cuh)。part_idx / cv_idx = 各算子的能量与 record 写到
  parts / cvs 数组的哪个下标(由调用方按 IR 的 energy partial 块排定)。

本批只提供 lowering 与实例化本身;哪些算子可以合并(合法性)属 V1-2,执行器接入属 V1-2/V1-3。
"""
from __future__ import annotations

import numpy as np

INSTANTIATIONS = {
    ("batch", "cv_distance_bias"): "kc_tpl_distance_batch",
    ("batch", "cv_contact_bias"): "kc_tpl_contact_batch",
    ("chain", ("vv_v_half",)): "kc_tpl_kick",
    ("chain", ("vv_x",)): "kc_tpl_drift",
    ("chain", ("vv_v_half", "vv_x")): "kc_tpl_kick_drift",
    ("block", "cv_contact_bias"): "kc_tpl_contact_block",   # V1-6:单 block 融合(F5),由 cost model 选用
    ("batch", "cv_torsion_bias"): "kc_tpl_torsion_batch",   # M-D 第二段(ABI 12)
    # ABI 13:torsion batch 组有重复二面角时 executor.lower 换用的共享模板(CSE lowering;不由 fusion 选,lookup 不查 "shared")
    ("shared", "cv_torsion_bias"): "kc_tpl_torsion_shared",
}

# 与库内清单字符串的对应(核对用)
_LIB_NAMES = {
    ("batch", "cv_distance_bias"): "batch:cv_distance_bias",
    ("batch", "cv_contact_bias"): "batch:cv_contact_bias",
    ("chain", ("vv_v_half",)): "chain:vv_v_half",
    ("chain", ("vv_x",)): "chain:vv_x",
    ("chain", ("vv_v_half", "vv_x")): "chain:vv_v_half+vv_x",
    ("block", "cv_contact_bias"): "block:cv_contact_bias",
    ("batch", "cv_torsion_bias"): "batch:cv_torsion_bias",
    ("shared", "cv_torsion_bias"): "shared:cv_torsion_bias",   # ABI 13
}


def lookup(kind, key):
    """kind ∈ {"batch", "chain", "block"};batch / block 的 key = type,chain 的 key = type 元组(按执行序)。
    "block" 是 batch 组的另一种 lowering(单 block 融合),组的合法性与 batch 相同。"""
    return INSTANTIATIONS.get((kind, key if kind in ("batch", "block") else tuple(key)))


def library_list(lib):
    return set(lib._dll.kc_tpl_instantiations().decode().split(","))


def consistent_with(lib):
    """Python 表与库内实例化清单是否一致(防两边漂移)。"""
    return set(_LIB_NAMES.values()) == library_list(lib)


def _table(t):
    return list(t["indices"] if isinstance(t, dict) else t)


def pack_distance(params_list, part_idx, cv_idx):
    ints = np.array([[p["i"], p["j"], pi, ci]
                     for p, pi, ci in zip(params_list, part_idx, cv_idx)], dtype=np.int32)
    dbls = np.array([[p["k"], p["d0"]] for p in params_list], dtype=np.float64)
    return ints.ravel(), dbls.ravel()


def pack_contact(params_list, part_idx, cv_idx):
    """返回 (gidx, ints, dbls, s_total, max_np):各算子的 A、B 组索引依次拼进 gidx。"""
    gidx, ints, dbls = [], [], []
    s_off, max_np = 0, 0
    for p, pi, ci in zip(params_list, part_idx, cv_idx):
        a, b = _table(p["group_a"]), _table(p["group_b"])
        a_off = len(gidx)
        gidx += a
        b_off = len(gidx)
        gidx += b
        ints.append([a_off, len(a), b_off, len(b), int(p["p"]), pi, ci, s_off])
        dbls.append([p["r0"], p["k"], p["c0"]])
        s_off += len(a) * len(b)
        max_np = max(max_np, len(a) * len(b))
    return (np.asarray(gidx, dtype=np.int32), np.asarray(ints, dtype=np.int32).ravel(),
            np.asarray(dbls, dtype=np.float64).ravel(), s_off, max_np)


TORSION_FUNC = {"none": 0, "cos": 1, "sin": 2}


def torsion_atoms(p, base_dir=None):
    """cv_torsion_bias 的 4 个原子(params["atoms"] 是索引表)。"""
    if "indices" in p["atoms"]:
        a = list(p["atoms"]["indices"])
    else:
        from pathlib import Path
        a = [int(v) for v in np.load(Path(base_dir) / p["atoms"]["indices_file"])]
    if len(a) != 4:
        raise ValueError(f"cv_torsion_bias 需要 4 个原子,实际 {len(a)}")
    return [int(v) for v in a]


def table_shape(p):
    """cv_torsion_table_bias 的表形状:[nx] 或 [nx, ny](ABI 15)。"""
    return [int(p["nx"])] + ([int(p["ny"])] if "atoms2" in p else []) + ([int(p["nz"])] if "atoms3" in p else [])


def table_coeffs(p, base_dir=None):
    """cv_torsion_table_bias 的初始系数(coeff_file;缺省全 0,即 MetaD 开始时的空表)。长度按 table_shape 核对。"""
    from ..runtime.table_spline import n_coefficients
    need = n_coefficients(table_shape(p))
    if "coeff_file" not in p:
        return np.zeros(need)
    from pathlib import Path
    c = np.ascontiguousarray(np.load(Path(base_dir or ".") / p["coeff_file"]), dtype=np.float64).ravel()
    if c.size != need:
        raise ValueError(f"cv_torsion_table_bias: {p['coeff_file']} 有 {c.size} 个系数,表形状 {table_shape(p)} 要 {need} 个")
    return c


TABLE_KIND = {"torsion": 0, "distance": 1, "angle": 2, "rmsd": 3, "coordination": 4, "path_s": 5, "path_z": 6, "com_distance": 7, "gyration": 8}


def table_axes(p, base_dir=None, refs=None):
    """cv_table_bias 的各轴:[(kind, atoms, lo, hi, clamp_lo, clamp_hi, extra)]。clamp 缺省 = 网格往里收 8 ulp
    (openmm-ES _clamp_limits;physics_contract §5 N1);给了 clamp_* 时再与之取交。周期表的 clamp 不用。
    extra:rmsd {"ref": [m, 3], "squared": 0 | 1};coordination {"group_b": [...], "r0": nm, "p": 偶数};
    path_s / path_z {"frames": [N, m, 3], "lambda": nm⁻²};com_distance {"group_b": [...], "weights": [na + nb] 或 None};
    gyration {"weights": [m] 或 None};
    其余 {}。
    refs:{轴后缀 "" / "2" / "3": rmsd 的 ref 或路径的 frames 数组},缺省从 base_dir/ref_file(frames_file)读。"""
    import math
    from pathlib import Path

    def table(t):
        return list(t["indices"]) if "indices" in t else [int(v) for v in np.load(Path(base_dir) / t["indices_file"])]

    axes = []
    for sfx in ("", "2", "3"):
        if "kind" + sfx not in p:
            continue
        kind = p["kind" + sfx]
        a = [int(v) for v in table(p["atoms" + sfx])]
        lo, hi = float(p["lo" + sfx]), float(p["hi" + sfx])
        m = 8 * math.ulp(max(abs(lo), abs(hi)))
        clo = max(float(p.get("clamp_lo" + sfx, lo)), lo + m)
        chi = min(float(p.get("clamp_hi" + sfx, hi)), hi - m)
        extra = {}
        if kind == "rmsd":
            ref = (refs or {}).get(sfx)
            if ref is None:
                ref = np.load(Path(base_dir or ".") / p["ref_file" + sfx])
            ref = np.ascontiguousarray(ref, dtype=np.float64)
            if ref.shape != (len(a), 3):
                raise ValueError(f"cv_table_bias 第 {sfx or '1'} 轴(rmsd):ref 形状 {ref.shape} ≠ ({len(a)}, 3)")
            extra = {"ref": ref, "squared": int(p.get("squared" + sfx, 0))}
        elif kind in ("path_s", "path_z"):
            fr = (refs or {}).get(sfx)
            if fr is None:
                fr = np.load(Path(base_dir or ".") / p["frames_file" + sfx])
            fr = np.ascontiguousarray(fr, dtype=np.float64)
            if fr.ndim != 3 or fr.shape[1:] != (len(a), 3) or fr.shape[0] < 2:
                raise ValueError(f"cv_table_bias 第 {sfx or '1'} 轴({kind}):frames 形状 {fr.shape} 应为 (N ≥ 2, {len(a)}, 3)")
            extra = {"frames": fr, "lambda": float(p["lambda" + sfx])}
        elif kind == "coordination":
            extra = {"group_b": [int(v) for v in table(p["atoms_b" + sfx])], "r0": float(p["r0" + sfx]),
                     "p": int(p["p" + sfx])}
        elif kind in ("com_distance", "gyration"):
            gb = [int(v) for v in table(p["atoms_b" + sfx])] if kind == "com_distance" else []
            w = None
            if "weights_file" + sfx in p:
                w = np.ascontiguousarray(np.load(Path(base_dir or ".") / p["weights_file" + sfx]), dtype=np.float64).ravel()
                if w.size != len(a) + len(gb) or not np.all(w > 0):
                    raise ValueError(f"cv_table_bias 第 {sfx or '1'} 轴({kind}):weights 要 {len(a) + len(gb)} 个正数"
                                     + ("(先组 A 后组 B)" if gb else "") + f",实际 {w.size} 个")
            extra = {"group_b": gb, "weights": w} if kind == "com_distance" else {"weights": w}
        axes.append((kind, a, lo, hi, clo, chi, extra))
    return axes


def pack_table(p, base_dir=None, refs=None):
    """cv_table_bias 的发射数据(kc_api.h CV_TABLE)。
    ints = [dim, periodic, kind1, kind2, kind3, 0, 0, 0, ax1[4], ax2[4], ax3[4], 尾部…]
      二面角 / 距离 / 角度:ax = 原子(不足 4 个填 −1);rmsd:ax = [组在 ints 里的起点, m, 0, 0];
      coordination:ax = [组 A 起点, na, 组 B 起点, nb];path_s / path_z:ax = [组起点, m, N, 0]。组的原子下标放在尾部。
    dbls = [lo, hi, clo, chi] × 3 + [e0, e1, e2, e3] × 3 + 尾部…
      rmsd:e = [squared, ref 在 dbls 里的起点, 补全坐标在 scratch 里的起点, 0];coordination:e = [r0, p, 0, 0]。
      path:e = [λ, 帧在 dbls 里的起点, scratch 起点, 0](帧各自去几何中心后放在尾部,[N, m, 3]);
      com_distance:ax = [组 A 起点, na, 组 B 起点, nb];e = [权重在 dbls 里的起点(−1 = 等权), 0, scratch 起点, 0];
      scratch 3(na + nb)(两组补全坐标)。gyration:ax = [组起点, m, 0, 0];e 同 com_distance;scratch 3m。
      rmsd 的参考坐标([m, 3])放在尾部。scratch:rmsd 3m;path 3m + 10N(补全坐标、各帧转动与 d_k / 系数)。
    返回 (ints, dbls, scratch 的 double 个数(至少 1))。"""
    axes = table_axes(p, base_dir, refs)
    ints = [len(axes), int(p["periodic"]), 0, 0, 0, 0, 0, 0] + [-1] * 12
    dbls = [0.0] * 24
    nscr = 0
    for k, (kind, a, lo, hi, clo, chi, ex) in enumerate(axes):
        ints[2 + k] = TABLE_KIND[kind]
        dbls[4 * k:4 * k + 4] = [lo, hi, clo, chi]
        base = 8 + 4 * k
        if kind in ("torsion", "distance", "angle"):
            ints[base:base + len(a)] = a
        elif kind == "rmsd":
            ints[base:base + 2] = [len(ints), len(a)]
            ints += a
            dbls[12 + 4 * k:12 + 4 * k + 3] = [float(ex["squared"]), float(len(dbls)), float(nscr)]
            dbls += [float(v) for v in ex["ref"].ravel()]
            nscr += 3 * len(a)
        elif kind in ("path_s", "path_z"):
            fr = ex["frames"]
            ints[base:base + 3] = [len(ints), len(a), fr.shape[0]]
            ints += a
            dbls[12 + 4 * k:12 + 4 * k + 3] = [ex["lambda"], float(len(dbls)), float(nscr)]
            dbls += [float(v) for v in (fr - fr.mean(axis=1, keepdims=True)).ravel()]
            nscr += 3 * len(a) + 10 * fr.shape[0]
        elif kind == "com_distance":
            ints[base:base + 2] = [len(ints), len(a)]
            ints += a
            ints[base + 2:base + 4] = [len(ints), len(ex["group_b"])]
            ints += ex["group_b"]
            woff = -1.0
            if ex["weights"] is not None:
                woff = float(len(dbls))
                dbls += [float(v) for v in ex["weights"]]
            dbls[12 + 4 * k:12 + 4 * k + 3] = [woff, 0.0, float(nscr)]
            nscr += 3 * (len(a) + len(ex["group_b"]))
        elif kind == "gyration":
            ints[base:base + 2] = [len(ints), len(a)]
            ints += a
            woff = -1.0
            if ex["weights"] is not None:
                woff = float(len(dbls))
                dbls += [float(v) for v in ex["weights"]]
            dbls[12 + 4 * k:12 + 4 * k + 3] = [woff, 0.0, float(nscr)]
            nscr += 3 * len(a)
        else:  # coordination
            ints[base:base + 2] = [len(ints), len(a)]
            ints += a
            ints[base + 2:base + 4] = [len(ints), len(ex["group_b"])]
            ints += ex["group_b"]
            dbls[12 + 4 * k:12 + 4 * k + 2] = [ex["r0"], float(ex["p"])]
    return np.asarray(ints, dtype=np.int32), np.asarray(dbls, dtype=np.float64), max(nscr, 1)


BIAS_FUNC = {"harmonic": 1, "upper_wall": 2, "lower_wall": 3}


def pack_bias(p, base_dir=None, refs=None):
    """cv_bias 的发射数据:CV 的 ints / dbls / scratch 同 pack_table(单轴;网格项不用,填 [0, 1]),
    加 (func, exp, κ, at, eps, offset)。refs:{"": rmsd ref 或路径 frames}。"""
    q = {k: v for k, v in p.items() if k not in ("func", "k", "at", "exp", "eps", "offset")}
    q.update(lo=0.0, hi=1.0, periodic=0, nx=2, table="unused")
    ints, dbls, nscr = pack_table(q, base_dir, refs)
    return ints, dbls, nscr, (BIAS_FUNC[p["func"]], int(p.get("exp", 2)), float(p["k"]), float(p["at"]),
                              float(p.get("eps", 1.0)), float(p.get("offset", 0.0)))


def torsion_dbls(p):
    """(k, at, A, B):A = c·cos(n·x0)、B = c·sin(n·x0) 在主机算好(kernel 不调用双精度 cos / sin,见 templates.cuh)。"""
    nx0 = int(p["n"]) * float(p["x0"])
    return [float(p["k"]), float(p["at"]), float(p["c"]) * np.cos(nx0), float(p["c"]) * np.sin(nx0)]


def torsion_groups(params_list, base_dir=None):
    """按共享项 torsion 的键(analysis/cse.py:4 原子,反向的 4 元组规范到同一键)分组。返回 [(原子, [成员下标…])],
    按首个成员出现的顺序;原子取该组第一个成员自己的原子序(反向 φ 相同)。"""
    groups, where = [], {}
    for k, p in enumerate(params_list):
        a = tuple(torsion_atoms(p, base_dir))
        key = min(a, tuple(reversed(a)))
        if key not in where:
            where[key] = len(groups)
            groups.append((list(a), []))
        groups[where[key]][1].append(k)
    return groups


TSH_MAX = 32  # torsion 共享:每组至多 32 个成员(一个 warp;templates.cuh k_torsion_shared)


def pack_torsion_shared(params_list, part_idx, cv_idx, base_dir=None):
    """ABI 13 torsion 共享(templates.cuh TSH_GI):ints = 成员表(同 pack_torsion,成员序不变,所以全局参数在 dbls 里
    的位置不变)+ 分组表 (a0, a1, a2, a3, start, count) + 成员序表;dbls 同 pack_torsion。返回 (ints, dbls, 分组数)。"""
    ints, dbls = pack_torsion(params_list, part_idx, cv_idx, base_dir)
    groups = torsion_groups(params_list, base_dir)
    gtab, order, ng = [], [], 0
    for atoms, mem in groups:  # kernel 一个 warp 一组:超过 32 个成员的组拆成几组(各自施力,结果不变)
        for c in range(0, len(mem), TSH_MAX):
            part = mem[c:c + TSH_MAX]
            gtab += atoms + [len(order), len(part)]
            order += part
            ng += 1
    return np.concatenate([ints, np.array(gtab + order, dtype=np.int32)]), dbls, ng


def pack_torsion(params_list, part_idx, cv_idx, base_dir=None):
    """ints[8] = (a0, a1, a2, a3, func, n, part_idx, cv_idx);dbls[4] = (k, at, A, B)(templates.cuh TORS_*)。"""
    ints = np.array([torsion_atoms(p, base_dir) + [TORSION_FUNC[p["func"]], int(p["n"]), pi, ci]
                     for p, pi, ci in zip(params_list, part_idx, cv_idx)], dtype=np.int32)
    dbls = np.array([torsion_dbls(p) for p in params_list], dtype=np.float64)
    return ints.ravel(), dbls.ravel()


# ---------------------------------------------------------------- cv_group(ABI 16,2026-12-16;P2.1 通用 CSE)
# 可进 cv_group 的算子:单 block CV 偏置一族(cv_bias / cv_table_bias / cv_rmsd_bias)与二面角模板偏置 cv_torsion_bias。
# 每个算子按 CV 拆成"节点"(CV 的几何定义)和"消费者"(偏置函数);节点按语义参数逐字段比对去重(不用 hash,同
# analysis/cse.py):同一 CV 只算一次。RMSD 节点有两个输出(√MSD、MSD),路径节点有两个输出(s、z),所以
# squared 不同的两个 RMSD 偏置、同一组帧上的 path_s 与 path_z 也共用一次计算。
CVGROUP_TYPES = ("cv_bias", "cv_table_bias", "cv_rmsd_bias", "cv_torsion_table_bias", "cv_torsion_bias")
TABLE_TYPES = ("cv_table_bias", "cv_torsion_table_bias")  # 带系数表的成员
CVGROUP_MAX_TABLES = 4      # 一次发射至多 4 张系数表(发射记录 s8..s11)
CVG_NODE_KIND = {"torsion": 0, "distance": 1, "angle": 2, "rmsd": 3, "coordination": 4, "path": 5,
                 "com_distance": 7, "gyration": 8}
CVG_NS = 32                 # 每个节点的状态 double 数(table_bias.cu CVG_NS)
CVG_CONSUMER_DBL = {"k": 0, "at": 1}   # 消费者 dbls 里可绑定全局参数的位置(相对该消费者的起点)


def _arr_key(a):
    a = np.ascontiguousarray(a, dtype=np.float64)
    return (a.shape, a.tobytes())


def as_table_params(op_type, p):
    """cv_torsion_table_bias 的参数写成等价的 cv_table_bias(二面角轴、周期、[−π, π];2026-12-22,D4)。两者的系数布局
    相同(都是 runtime/table_spline.coefficients;tests/md/test_table_bias.py test_periodic_matches_torsion_table_op)。"""
    if op_type != "cv_torsion_table_bias":
        return p
    q = dict(p, periodic=1, kind="torsion", lo=-np.pi, hi=np.pi)
    if "atoms2" in p:
        q.update(kind2="torsion", lo2=-np.pi, hi2=np.pi)
    return q


def cv_node_size(kind, atoms, extra):
    """组 CV 节点的规模 (种类, x, y):cost.Model.cv_node 与 runtime/cv_node_bench 用的规模量。"""
    if kind == "path":
        return (kind, len(atoms), int(extra["frames"].shape[0]))
    if kind == "coordination":
        return (kind, len(atoms) * len(extra["group_b"]), int(extra["p"]))
    return (kind, len(atoms) + (len(extra["group_b"]) if kind == "com_distance" else 0), 1)


def cv_nodes_of(op_type, p, base_dir=None, refs=None):
    """一个算子用到的 CV 节点:[(key, kind, atoms, extra, out)]。key 是语义参数本身(逐字段比对);out = 节点的第几个输出。
    extra 同 table_axes(rmsd 的 ref、路径的 frames / λ、配位数的组 B / r0 / p、组心距离 / 回转半径的权重)。"""
    if op_type == "cv_torsion_bias":
        a = [int(v) for v in torsion_atoms(p, base_dir)]
        return [(("torsion", min(tuple(a), tuple(reversed(a)))), "torsion", a, {}, 0)]
    if op_type == "cv_rmsd_bias":
        from pathlib import Path
        g = [int(v) for v in _table_list(p["group"], base_dir)]
        ref = refs if isinstance(refs, np.ndarray) else (refs or {}).get("")  # executor 给 cv_rmsd_bias 的 refs 是数组
        if ref is None:
            ref = np.load(Path(base_dir or ".") / p["ref_file"])
        ref = np.ascontiguousarray(ref, dtype=np.float64)
        if ref.shape != (len(g), 3):
            raise ValueError(f"cv_rmsd_bias: ref 形状 {ref.shape} ≠ ({len(g)}, 3)")
        return [(("rmsd", tuple(g), _arr_key(ref)), "rmsd", g, {"ref": ref}, int(p.get("squared", 0)))]
    if op_type == "cv_bias":
        q = {k: v for k, v in p.items() if k not in ("func", "k", "at", "exp", "eps", "offset")}
        q.update(lo=0.0, hi=1.0, periodic=0, nx=2, table="unused")
        axes = table_axes(q, base_dir, refs)
    elif op_type in TABLE_TYPES:
        axes = table_axes(as_table_params(op_type, p), base_dir, refs)
    else:
        raise ValueError(f"cv_group 不支持 {op_type}")
    out = []
    for kind, a, _lo, _hi, _clo, _chi, ex in axes:
        if kind in ("torsion", "angle"):
            key, ex2, o = (kind, min(tuple(a), tuple(reversed(a)))), {}, 0
        elif kind == "distance":
            key, ex2, o = (kind, min(a[0], a[1]), max(a[0], a[1])), {}, 0
        elif kind == "rmsd":
            key, ex2, o = ("rmsd", tuple(a), _arr_key(ex["ref"])), {"ref": ex["ref"]}, int(ex["squared"])
        elif kind in ("path_s", "path_z"):
            key = ("path", tuple(a), _arr_key(ex["frames"]), float(ex["lambda"]))
            ex2, o = {"frames": ex["frames"], "lambda": float(ex["lambda"])}, 0 if kind == "path_s" else 1
            kind = "path"
        elif kind == "coordination":
            key, ex2, o = (kind, tuple(a), tuple(ex["group_b"]), float(ex["r0"]), int(ex["p"])), ex, 0
        elif kind == "com_distance":
            w = ex["weights"]
            key = (kind, tuple(a), tuple(ex["group_b"]), None if w is None else _arr_key(w))
            ex2, o = ex, 0
        elif kind == "gyration":
            w = ex["weights"]
            key, ex2, o = (kind, tuple(a), None if w is None else _arr_key(w)), ex, 0
        else:
            raise ValueError(f"cv_group: 未知 CV 种类 {kind!r}")
        out.append((key, kind, list(a), ex2, o))
    return out


def _table_list(t, base_dir=None):
    from pathlib import Path
    if "indices" in t:
        return list(t["indices"])
    return [int(v) for v in np.load(Path(base_dir or ".") / t["indices_file"])]


def cv_group_tables(op_types, params_list):
    """这一组用到的系数表名(按首次出现),TABLE_TYPES 才有。"""
    names = []
    for t, p in zip(op_types, params_list):
        if t in TABLE_TYPES and p["table"] not in names:
            names.append(p["table"])
    return names


def cv_group_stats(op_types, params_list, base_dir=None, refs_list=None):
    """(请求的节点数, 唯一节点数, 唯一小节点数, 唯一组节点数):给 cost model 与 explain 用。"""
    seen, small, req = {}, 0, 0
    for t, p, r in zip(op_types, params_list, refs_list or [None] * len(op_types)):
        for key, kind, _a, _ex, _o in cv_nodes_of(t, p, base_dir, r):
            req += 1
            if key not in seen:
                seen[key] = kind
                small += kind in ("torsion", "distance", "angle")
    return req, len(seen), small, len(seen) - small


def pack_cv_group(op_types, params_list, part_idx, cv_idx, base_dir=None, refs_list=None):
    """kc_tpl_cv_group 的发射数据(table_bias.cu k_cv_group)。返回 dict:
    ints / dbls(numpy)、U、K、scratch double 数、tables(系数表名,按 c0..c3 顺序)、consumer_dbl_base(消费者 dbls 起点,
    绑定全局参数用:第 k 个成员的参数在 base + 20k + CVG_CONSUMER_DBL[名字])、requested / unique(节点请求数 / 唯一数)。"""
    K = len(op_types)
    nodes, where = [], {}   # nodes: [(kind, atoms, extra)]
    cons = []               # 每个消费者:[(节点号, 输出号)…]
    req = 0
    for t, p, r in zip(op_types, params_list, refs_list or [None] * K):
        use = []
        for key, kind, a, ex, o in cv_nodes_of(t, p, base_dir, r):
            req += 1
            if key not in where:
                where[key] = len(nodes)
                nodes.append((kind, a, ex))
            use.append((where[key], o))
        cons.append(use)
    U = len(nodes)
    tables = cv_group_tables(op_types, params_list)
    if len(tables) > CVGROUP_MAX_TABLES:
        raise ValueError(f"cv_group: 至多 {CVGROUP_MAX_TABLES} 张系数表,这一组有 {len(tables)} 张")
    ints = [0] * (8 * U + 16 * K)
    dbls = [0.0] * (4 * U + 20 * K)
    nwork = 0
    for u, (kind, a, ex) in enumerate(nodes):
        b = 8 * u
        ints[b] = CVG_NODE_KIND[kind]
        e = 4 * u
        if kind in ("torsion", "distance", "angle"):
            ints[b + 1:b + 5] = list(a) + [-1] * (4 - len(a))
        elif kind == "rmsd":
            ints[b + 1:b + 3] = [len(ints), len(a)]
            ints += a
            dbls[e:e + 3] = [0.0, float(len(dbls)), float(nwork)]
            dbls += [float(v) for v in ex["ref"].ravel()]
            nwork += 3 * len(a)
        elif kind == "path":
            fr = ex["frames"]
            ints[b + 1:b + 4] = [len(ints), len(a), fr.shape[0]]
            ints += a
            dbls[e:e + 3] = [ex["lambda"], float(len(dbls)), float(nwork)]
            dbls += [float(v) for v in (fr - fr.mean(axis=1, keepdims=True)).ravel()]
            nwork += 3 * len(a) + 10 * fr.shape[0]
        elif kind == "coordination":
            ints[b + 1:b + 3] = [len(ints), len(a)]
            ints += a
            ints[b + 3:b + 5] = [len(ints), len(ex["group_b"])]
            ints += ex["group_b"]
            dbls[e:e + 2] = [ex["r0"], float(ex["p"])]
        elif kind in ("com_distance", "gyration"):
            gb = ex.get("group_b", []) if kind == "com_distance" else []
            ints[b + 1:b + 3] = [len(ints), len(a)]
            ints += a
            if kind == "com_distance":
                ints[b + 3:b + 5] = [len(ints), len(gb)]
                ints += gb
            woff = -1.0
            if ex["weights"] is not None:
                woff = float(len(dbls))
                dbls += [float(v) for v in ex["weights"]]
            dbls[e:e + 3] = [woff, 0.0, float(nwork)]
            nwork += 3 * (len(a) + len(gb))
    for k, (t, p) in enumerate(zip(op_types, params_list)):
        I = 8 * U + 16 * k
        P = 4 * U + 20 * k
        use = cons[k]
        ints[I + 1] = len(use)
        for a, (nd, o) in enumerate(use):
            ints[I + 2 + a] = nd
            ints[I + 5 + a] = o
        ints[I + 14], ints[I + 15] = int(part_idx[k]), int(cv_idx[k])
        if t == "cv_bias":
            ints[I] = BIAS_FUNC[p["func"]]
            ints[I + 13] = int(p.get("exp", 2))
            dbls[P:P + 4] = [float(p["k"]), float(p["at"]), float(p.get("eps", 1.0)), float(p.get("offset", 0.0))]
        elif t == "cv_rmsd_bias":
            ints[I], ints[I + 13] = 1, 2
            dbls[P:P + 4] = [float(p["k"]), float(p["at"]), 1.0, 0.0]
        elif t == "cv_torsion_bias":
            ints[I], ints[I + 9], ints[I + 13] = 4, int(p["n"]), TORSION_FUNC[p["func"]]
            kk, at, A, B = torsion_dbls(p)
            dbls[P:P + 6] = [kk, at, 0.0, 0.0, A, B]
        else:  # TABLE_TYPES
            p = as_table_params(t, p)
            axes = table_axes(p, base_dir, (refs_list or [None] * K)[k])
            ints[I] = 0
            ints[I + 8] = tables.index(p["table"])
            ints[I + 9:I + 12] = [int(p["nx"]), int(p.get("ny", 0)), int(p.get("nz", 0))]
            ints[I + 12] = int(p["periodic"])
            for a, (_kind, _at, lo, hi, clo, chi, _ex) in enumerate(axes):
                dbls[P + 4 + 4 * a:P + 8 + 4 * a] = [lo, hi, clo, chi]
    return {"ints": np.asarray(ints, dtype=np.int32), "dbls": np.asarray(dbls, dtype=np.float64), "U": U, "K": K,
            "nscr": CVG_NS * U + max(nwork, 1), "tables": tables, "consumer_dbl_base": 4 * U,
            "requested": req, "unique": U}
