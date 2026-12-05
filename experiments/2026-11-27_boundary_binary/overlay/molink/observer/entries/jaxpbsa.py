"""POC 步 3:JAXPBSA 侧入口的临时副本。

正式版即 JAXPBSA 仓的新文件 jaxpbsa/molink_entry.py(JAXPBSA_OBSERVER_DESIGN
§2.4/§3:两个新文件、不改任何现有文件、不加依赖);本副本放在 POC 目录里,
JAXPBSA 仓一行不动(用户 2026-11-15:"开工写到另外一个临时的文件里 别直接
动主线")。

与 11-07 稿 §2.4 的差异(本稿 §4):CSV 不在 worker 写,入口只负责
build → analyze;违规判定(与 PBSAReporter._violation 同一逻辑)折进 flag。
"""

from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from openmm import XmlSerializer, unit
from openmm.app import PDBFile

# POC hack:jaxpbsa 不在 openmm_dev 里安装,从 checkout 导入。
# 正式版入口住在 jaxpbsa 包内,不需要这一段。
JAXPBSA_ROOT = "/home/ruigengji/JAXPBSA"


def _jaxpbsa():
    try:
        import jaxpbsa
    except ImportError:
        sys.path.insert(0, JAXPBSA_ROOT)
        import jaxpbsa
    return jaxpbsa


def write_instance_files(system, topology, solute_idx, ligand_local_idx,
                         ref_coords_A, out_dir, analyzer_kwargs=None,
                         full_positions_A=None, margin_min=None, precision=None,
                         cache_dir=None):
    """把现有对象写成实例文件(契约 §2 不传 pickle),返回可直接放进
    instance["module"]["config"] 的 dict。作业目录里的文件由调用方管理。

    - PDB 只用来回读 Topology(build 不读其中坐标;参考坐标走 ref_coords.npy)。溶剂化体系里
      溶质只是一部分:给 full_positions_A(全体系 Å)就用它;不给时溶质行填参考坐标、其余填 0
      (2026-11-15 验收 B1:初版直接拿溶质坐标写全拓扑,溶剂化体系上抛 ValueError)。
    - 数组型分析器参数(如 pilot_coords_A,[T,N,3])存成 .npy,config 里写 {"npy": 路径},build 读回
      (验收 B2:初版只能传 JSON,推荐的 pilot 定尺传不过去)。
    - margin_min:flag 阈值覆盖(同 PBSAReporter.margin_min;None = analyzer.margin_flag)。
    - precision:worker 里的 jaxpbsa 数组精度(32 / 64);None = 父进程当前的 jaxpbsa.dtype()
      (同 AsyncPBSAReporter.from_system 的"父进程精度显式转给 worker",online_async.py:229-236;验收 B7)。
    - cache_dir:XLA 持久编译缓存目录;None = jaxpbsa 默认 ~/.cache/jaxpbsa-xla
      (原版 worker 恒调用 enable_compilation_cache,online_async.py:65;验收 B8)。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    system_xml = out_dir / "system.xml"
    system_xml.write_text(XmlSerializer.serialize(system))
    topology_pdb = out_dir / "topology.pdb"
    ref = np.asarray(ref_coords_A, dtype=np.float64)
    idx = np.asarray(solute_idx, dtype=int)
    n_all = topology.getNumAtoms()
    if full_positions_A is not None:
        full = np.asarray(full_positions_A, dtype=np.float64)
    else:
        full = np.zeros((n_all, 3))
        full[idx] = ref
    if full.shape != (n_all, 3):
        raise ValueError(f"full_positions_A 形状 {full.shape} 与拓扑原子数 {n_all} 不符")
    with topology_pdb.open("w") as handle:
        PDBFile.writeFile(topology, unit.Quantity(full, unit.angstrom), handle)
    np.save(out_dir / "solute_idx.npy", np.asarray(solute_idx, dtype=int))
    np.save(out_dir / "ligand_local_idx.npy",
            np.asarray(ligand_local_idx, dtype=int))
    np.save(out_dir / "ref_coords.npy", ref)
    kwargs = dict(analyzer_kwargs or {})
    if "pb_params" in kwargs and not isinstance(kwargs["pb_params"], dict):
        kwargs["pb_params"] = asdict(kwargs["pb_params"])  # PBParams → 纯 JSON
    for key, value in list(kwargs.items()):
        if isinstance(value, np.ndarray):
            path = out_dir / f"kw_{key}.npy"
            np.save(path, value)
            kwargs[key] = {"npy": str(path)}
    config = {
        "system_xml": str(system_xml), "topology_pdb": str(topology_pdb),
        "solute_idx": str(out_dir / "solute_idx.npy"),
        "ligand_local_idx": str(out_dir / "ligand_local_idx.npy"),
        "ref_coords": str(out_dir / "ref_coords.npy"),
        "analyzer_kwargs": kwargs,
    }
    if margin_min is not None:
        config["margin_min"] = float(margin_min)
    if precision is None:
        precision = int(np.dtype(_jaxpbsa().dtype()).itemsize * 8)
    config["precision"] = int(precision)
    if cache_dir is not None:
        config["cache_dir"] = str(cache_dir)
    return config


def _violation(out: dict, margin_flag: float, sa_err: str = "") -> str | None:
    """PBSAReporter._violation 的移植(online.py:420-448);solver_iters 已拆成
    iter_c/iter_r/iter_l,消息里用它们。"""
    for key in ("e_coul_rl", "e_lj_rl", "g_pb_complex", "g_pb_receptor",
                "g_pb_ligand", "delta_g_pb", "delta_g_sa", "delta_g_mmpbsa",
                "sasa_complex", "sasa_receptor", "sasa_ligand", "margin_A"):
        if key in out and not np.isfinite(out[key]):
            return f"{key} contains NaN/Inf: 本帧不可用"
    if np.isinf(out["margin_lig_A"]):
        return "margin_lig_A contains Inf: 本帧不可用"
    m = out["margin_A"]
    if m < 0:
        return (f"margin_A = {m:.2f} Å < 0: 溶质已触到网格边界, 越界原子被 "
                "clip+权重置零悄悄丢掉, 本帧 delta_g_pb 偏小, 不可用")
    if m < margin_flag:
        return (f"margin_A = {m:.2f} Å < margin_min {margin_flag:.1f}: "
                "Dirichlet 边界贴脸, 本帧 ΔG_PB 的边界误差超标")
    if not out["converged"]:
        return f"PB 未收敛: iters = {out['iter_c']},{out['iter_r']},{out['iter_l']}"
    if out["margin_lig_A"] < 0:
        return (f"margin_lig_A = {out['margin_lig_A']:.2f} Å < 0: 配体构象撑出了"
                "紧盒, 本帧 G_L 不可用 —— 加大 padding_lig")
    if not out["sa_ok"]:
        return f"SA 失败: {sa_err}"
    return None


def build(config: dict):
    """worker 里调用一次;config = 实例配置的 module 部分(纯 JSON)。
    返回 analyze(coords_A[N,3] float64, Å) -> dict(全标量 + flag)。"""
    jaxpbsa = _jaxpbsa()
    from jaxpbsa.online import OnlineMMPBSA

    # 与原版 worker 的 _OnlineFactory 同序(online_async.py:61-65):先定精度,再开持久编译缓存
    if config.get("precision") is not None:
        jaxpbsa.set_precision(int(config["precision"]))
    jaxpbsa.enable_compilation_cache(config.get("cache_dir"))

    system = XmlSerializer.deserialize(Path(config["system_xml"]).read_text())
    topology = PDBFile(config["topology_pdb"]).topology
    solute_idx = np.load(config["solute_idx"])
    ligand_local_idx = np.load(config["ligand_local_idx"])
    ref_coords = np.load(config["ref_coords"])
    kwargs = dict(config.get("analyzer_kwargs") or {})
    if isinstance(kwargs.get("pb_params"), dict):
        from jaxpbsa.pb import PBParams
        kwargs["pb_params"] = PBParams(**kwargs["pb_params"])
    for key, value in list(kwargs.items()):  # {"npy": 路径} → 数组(write_instance_files 写的)
        if isinstance(value, dict) and set(value) == {"npy"}:
            kwargs[key] = np.load(value["npy"])
    analyzer = OnlineMMPBSA(system, topology, solute_idx, ligand_local_idx,
                            ref_coords, **kwargs)
    # flag 阈值:同 PBSAReporter.margin_min(online.py:396-401),缺省 analyzer.margin_flag,须有限非负
    margin_flag = float(analyzer.margin_flag if config.get("margin_min") is None
                        else config["margin_min"])
    if not np.isfinite(margin_flag) or margin_flag < 0:
        raise ValueError("margin_min must be finite and nonnegative")

    def analyze(coords_A):
        out = analyzer(coords_A)
        it = out.pop("solver_iters")
        out.update(iter_c=int(it[0]), iter_r=int(it[1]), iter_l=int(it[2]))
        sa_err = out.pop("sa_error", "")  # 偶发字段,折进 flag;结果列保持稳定
        out["flag"] = _violation(out, margin_flag, sa_err)
        return out

    analyze.ref_extent = float(analyzer.ref_extent)
    analyze.warmup_time_s = float(analyzer.warmup_time_s)
    analyze.metadata = {"sizing": dict(analyzer.sizing), "margin_flag": margin_flag}
    return analyze


def build_hir(config: dict):
    """HamiltonianIR observable_record 入口(ADR-006 第 3 条;施工计划 H1-3)。

    同一份 config、同一个 build;只把调用约定换成 fn(positions_nm, box, params, lambdas) -> dict,
    nm→Å 在这里换(HamiltonianIR 只给规范 nm)。box / params / lambdas 本插件不用。"""
    analyze = build(config)

    def record(positions, box, params, lambdas):
        return analyze(np.asarray(positions, dtype=np.float64) * 10.0)

    record.metadata = getattr(analyze, "metadata", {})
    return record
