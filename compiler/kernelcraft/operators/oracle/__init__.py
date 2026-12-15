"""CPU float64 oracle(04 §2.1 轨道 A;03 批次 3)。

同一势定义的独立 numpy 实现,与 CUDA kernel 不共享数值代码(防"同错")。
覆盖 05 §3 中用户 spec 可写的五个内建 type;elaborated 算子(force_zero、
vv 四段、energy_reduce)不在本层——它们属执行器/积分,另行验证。

入口:
    evaluate(op_type, params, positions, box=None, bonds=(), base_dir=None)
        → {"energy": float | None, "forces": ndarray[N,3] | None,
           "records": {record 名: float}}
    energy_only(...) → 能量(接受 complex 坐标;complex-step 测 F = -∇U 用)
record 名与注册表一致:cv_value(两个 CV)、rmsd(rmsd_observer)。
box:pbc=false 时传 None。base_dir:indices_file / ref_file 的相对基准目录。

未确认(Claude 推断,05 未规定;改动需用户确认):
- cv_contact_bias:group_a 与 group_b 有公共原子时,a == b 的自对跳过;
  其余 (a, b) 按 Σ_{a∈A,b∈B} 字面计数(同一对可在两组里各算一次)。
- rmsd_observer:"去质心"用不加权几何中心;组坐标不做 PBC 展开
  (V0 积分不包裹坐标,ref 需与组坐标处于同一镜像)。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .bonded import harmonic_bond, harmonic_bond_energy
from .cv import (cv_contact_bias, cv_contact_energy, cv_distance_bias,
                 cv_distance_energy, cv_torsion_bias, cv_torsion_energy, cv_torsion_table_bias, cv_table_bias, cv_rmsd_bias, cv_bias)
from .nonbonded import lj_cutoff, lj_cutoff_energy
from .rmsd import kabsch_rmsd

USER_TYPES = ("harmonic_bond", "lj_cutoff", "cv_distance_bias",
              "cv_contact_bias", "rmsd_observer", "cv_torsion_bias", "cv_torsion_table_bias", "cv_table_bias", "cv_rmsd_bias", "cv_bias")


def _table(t, base_dir):
    """索引表 {"indices": [...]} 或 {"indices_file": 相对路径}(05 §3)。"""
    if "indices" in t:
        return np.asarray(t["indices"], dtype=np.int64)
    return np.load(Path(base_dir) / t["indices_file"]).astype(np.int64)


def _contact_args(params, base_dir):
    return (_table(params["group_a"], base_dir), _table(params["group_b"], base_dir),
            params["r0"], params["p"], params["k"], params["c0"])


def evaluate(op_type, params, positions, box=None, bonds=(), base_dir=None):
    x = np.asarray(positions, dtype=np.float64)
    if op_type == "harmonic_bond":
        e, f = harmonic_bond(x, bonds, params["k"], params["r0"], box)
        return {"energy": e, "forces": f, "records": {}}
    if op_type == "lj_cutoff":
        e, f = lj_cutoff(x, params["epsilon"], params["sigma"], params["cutoff"],
                         bonds, box)
        return {"energy": e, "forces": f, "records": {}}
    if op_type == "cv_distance_bias":
        e, f, d = cv_distance_bias(x, params["i"], params["j"], params["k"],
                                   params["d0"], box)
        return {"energy": e, "forces": f, "records": {"cv_value": d}}
    if op_type == "cv_contact_bias":
        e, f, c = cv_contact_bias(x, *_contact_args(params, base_dir), box)
        return {"energy": e, "forces": f, "records": {"cv_value": c}}
    if op_type == "cv_torsion_bias":  # M-D 第二段;力为中心有限差分(见 cv.py)
        atoms = [int(v) for v in _table(params["atoms"], base_dir)]
        e, f, v = cv_torsion_bias(x, atoms, params["func"], params["n"], params["x0"], params["c"],
                                  params["k"], params["at"], box)
        return {"energy": e, "forces": f, "records": {"cv_value": v}}
    if op_type == "cv_torsion_table_bias":  # ABI 15
        from ...lowering import templates as tpl
        sets = [[int(v) for v in _table(params["atoms"], base_dir)]]
        if "atoms2" in params:
            sets.append([int(v) for v in _table(params["atoms2"], base_dir)])
        e, f, v = cv_torsion_table_bias(x, sets, tpl.table_shape(params), tpl.table_coeffs(params, base_dir), box)
        return {"energy": e, "forces": f, "records": {"cv_value": v}}
    if op_type == "cv_table_bias":  # ABI 15
        from ...lowering import templates as tpl
        e, f, v = cv_table_bias(x, tpl.table_axes(params, base_dir), int(params["periodic"]), tpl.table_shape(params),
                                tpl.table_coeffs(params, base_dir), box)
        return {"energy": e, "forces": f, "records": {"cv_value": v}}
    if op_type == "cv_bias":  # ABI 15
        from ...lowering import templates as tpl
        q = {kk: vv for kk, vv in params.items() if kk not in ("func", "k", "at", "exp", "eps", "offset")}
        q.update(lo=0.0, hi=1.0)
        (ax,) = tpl.table_axes(q, base_dir)
        e, f, v = cv_bias(x, ax, params["func"], params["k"], params["at"], params.get("exp", 2),
                          params.get("eps", 1.0), params.get("offset", 0.0), box)
        return {"energy": e, "forces": f, "records": {"cv_value": v}}
    if op_type == "cv_rmsd_bias":  # ABI 15
        group = _table(params["group"], base_dir)
        ref = np.load(Path(base_dir) / params["ref_file"]) \
            if isinstance(params["ref_file"], str) else np.asarray(params["ref_file"])
        e, f, v = cv_rmsd_bias(x, group, ref, params["k"], params["at"], params.get("squared", 0), box)
        return {"energy": e, "forces": f, "records": {"cv_value": v}}
    if op_type == "rmsd_observer":
        group = _table(params["group"], base_dir)
        ref = np.load(Path(base_dir) / params["ref_file"]) \
            if isinstance(params["ref_file"], str) else np.asarray(params["ref_file"])
        return {"energy": None, "forces": None,
                "records": {"rmsd": kabsch_rmsd(x[group], ref)}}
    from ...api import operators_registry as reg  # register_operator 登记的算子带自己的 oracle(D1)
    e = reg.OPERATORS.get(op_type)
    if e is not None and callable(e.get("oracle")):
        return e["oracle"](params, x, box=box, bonds=bonds, base_dir=base_dir)
    raise ValueError(f"oracle 不覆盖 type {op_type!r}(仅 {USER_TYPES})")


def energy_only(op_type, params, positions, box=None, bonds=(), base_dir=None):
    x = positions
    if op_type == "harmonic_bond":
        return harmonic_bond_energy(x, bonds, params["k"], params["r0"], box)
    if op_type == "lj_cutoff":
        return lj_cutoff_energy(x, params["epsilon"], params["sigma"],
                                params["cutoff"], bonds, box)
    if op_type == "cv_distance_bias":
        return cv_distance_energy(x, params["i"], params["j"], params["k"],
                                  params["d0"], box)
    if op_type == "cv_contact_bias":
        return cv_contact_energy(x, *_contact_args(params, base_dir), box)
    raise ValueError(f"energy_only 不覆盖 type {op_type!r}")
