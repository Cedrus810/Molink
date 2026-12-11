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
