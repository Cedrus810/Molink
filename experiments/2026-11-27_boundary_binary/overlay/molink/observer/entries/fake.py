"""行为测试用的假分析器入口:复刻 jaxpbsa tests/test_online_async.py 的
ControlledFactory / ControlledAnalyzer 语义(gate/started/failure/margin),
外加 flag 判定(PBSAReporter._violation 的简化移植)。

config 键:
    gate / started : 测试门控文件路径(分析前等 gate、开工时 touch started)
    failure        : None | "init" | "compute" | "crash" | "margin"
    ref_extent     : 元数据里的参考包围盒对角线(默认 2.0)
    margin_flag    : flag 阈值(默认 0.5,对应 analyzer.margin_flag)
    fields_mode    : None | "extra" | "missing"(测 runtime 第一帧字段检查)
    inplace        : True 时分析前原地改输入坐标(测 worker 给的是可写数组,验收 B5)
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np


def _violation(out: dict, margin_flag: float) -> str | None:
    for key in ("e_coul_rl", "e_lj_rl", "g_pb_complex", "g_pb_receptor",
                "g_pb_ligand", "delta_g_pb", "delta_g_sa", "delta_g_mmpbsa",
                "sasa_complex", "sasa_receptor", "sasa_ligand", "margin_A"):
        if key in out and not np.isfinite(out[key]):
            return f"{key} contains NaN/Inf: 本帧不可用"
    m = out["margin_A"]
    if m < 0:
        return (f"margin_A = {m:.2f} Å < 0: 溶质已触到网格边界, 本帧不可用")
    if m < margin_flag:
        return (f"margin_A = {m:.2f} Å < margin_min {margin_flag:.1f}: "
                "Dirichlet 边界贴脸, 本帧 ΔG_PB 边界误差超标")
    if not out["converged"]:
        return f"PB 未收敛: iters = {out['iter_c']},{out['iter_r']},{out['iter_l']}"
    if out["margin_lig_A"] < 0:
        return f"margin_lig_A = {out['margin_lig_A']:.2f} Å < 0: 本帧 G_L 不可用"
    if not out["sa_ok"]:
        return "SA 失败"
    return None


def build(config: dict):
    gate = config.get("gate")
    started = config.get("started")
    failure = config.get("failure")
    ref_extent = float(config.get("ref_extent", 2.0))
    margin_flag = float(config.get("margin_flag", 0.5))
    fields_mode = config.get("fields_mode")
    inplace = bool(config.get("inplace"))

    if failure == "init":
        raise ValueError("invalid analyzer configuration")

    def analyze(coords):
        if started:
            Path(started).touch()
        if gate:
            deadline = time.monotonic() + 20
            while not Path(gate).exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("test did not release the analyzer")
                time.sleep(0.01)
        if inplace:
            coords *= 1.0  # 只读数组上会抛 ValueError: assignment destination is read-only
        if failure == "compute":
            raise ValueError("analysis failed")
        if failure == "crash":
            os._exit(17)  # 本测试工厂不持有 CUDA context
        energy = float(np.asarray(coords).sum())
        out = dict(
            e_coul_rl=energy, e_lj_rl=0.0,
            g_pb_complex=3.0, g_pb_receptor=1.0, g_pb_ligand=1.0, delta_g_pb=1.0,
            sasa_complex=3.0, sasa_receptor=2.0, sasa_ligand=2.0, delta_g_sa=-1.0,
            delta_g_mmpbsa=energy, iter_c=3, iter_r=2, iter_l=1,
            converged=True, sa_ok=True,
            margin_A=-1.0 if failure == "margin" else 2.0, margin_lig_A=1.0)
        if fields_mode == "extra":
            out["stray_field"] = 1.0
        if fields_mode == "missing":
            del out["delta_g_mmpbsa"]
        out["flag"] = None if fields_mode else _violation(out, margin_flag)
        return out

    analyze.ref_extent = ref_extent
    analyze.warmup_time_s = 0.0
    analyze.margin_flag = margin_flag
    return analyze
