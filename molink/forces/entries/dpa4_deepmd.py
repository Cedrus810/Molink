"""DPA4（OpenMMML-DPA4C 的 DeepmdForce，libdeepmd + .pt2）作为 `openmm_force` force_provider 的 builder。

manifest：molink/forces/manifests/dpa4_deepmd.yaml。插件与模型都用 OpenMMML-DPA4C 现成的（不改那个仓）；
环境 openmm_dpa4c（从 openmm_dev 克隆，用户 2026-11-19 说明）。

实例配置（JSON / dict）：
  model         .pt2 路径（必填；与 GPU 架构绑定：2080 Ti 用 sm_75 产物，5090 要在本机冻结 sm_120 产物）
  symbols       元素符号列表，system 序，长度 = 粒子数（必填；或用 symbols_file：每行一个 / 逗号分隔）
  charge        体系总电荷（默认 0）
  multiplicity  自旋多重度（默认 1）
  periodic      是否周期（必填 true/false）。不从 System 推断：System.usesPeriodicBoundaryConditions() 由已有的 Force 决定，
                builder 被调用时 System 里可能还没有 Force，会误判为非周期（2026-11-19 端到端第一次就错在这里：能量差 937 kJ/mol）
  nativeml_python  openmm_nativeml 包所在目录（默认 OpenMMML-DPA4C/build/python；已在 PYTHONPATH 上就不用）
  force_group   由 molink.forces.attach 处理
注意（experiments/2026-11-19_dpa4_molink_coexist/RESULTS.md §2）：System 里有带 cutoff 的 NonbondedForce 时（mixed），
OpenMM 持有的坐标相对 setPositions 输入有约 1e-7 nm 的舍入，单点对照的参照要用 OpenMM 读回的坐标算。
"""
from __future__ import annotations

import os
import sys

NATIVEML_PYTHON = "/home/ruigengji/OpenMMML-DPA4C/build/python"


def _nativeml(path: str | None):
    try:
        import openmm_nativeml
    except ImportError:
        sys.path.insert(0, path or NATIVEML_PYTHON)
        import openmm_nativeml
    return openmm_nativeml


def _symbols(instance: dict) -> list[str]:
    if "symbols" in instance:
        sym = instance["symbols"]
        if not isinstance(sym, (list, tuple)) or not all(isinstance(s, str) and s for s in sym):
            raise ValueError("dpa4_deepmd: instance 'symbols' must be a list of element symbols")
        return list(sym)
    if "symbols_file" in instance:
        with open(instance["symbols_file"]) as fh:
            text = fh.read()
        return [s for s in text.replace(",", " ").split() if s]
    raise ValueError("dpa4_deepmd: instance needs 'symbols' (or 'symbols_file')")


def build(instance: dict, system):
    model = instance.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError("dpa4_deepmd: instance 'model' (.pt2 path) is required")
    if not os.path.isfile(model):
        raise ValueError(f"dpa4_deepmd: model file not found: {model}")
    sym = _symbols(instance)
    n = system.getNumParticles()
    if len(sym) != n:
        raise ValueError(f"dpa4_deepmd: {len(sym)} symbols for a System with {n} particles")
    periodic = instance.get("periodic")
    if not isinstance(periodic, bool):
        raise ValueError("dpa4_deepmd: instance 'periodic' (true/false) is required")
    charge = instance.get("charge", 0)
    mult = instance.get("multiplicity", 1)
    if not isinstance(charge, int) or isinstance(charge, bool) or not isinstance(mult, int) or mult < 1:
        raise ValueError("dpa4_deepmd: 'charge' must be an integer and 'multiplicity' an integer >= 1")
    nml = _nativeml(instance.get("nativeml_python"))
    return nml.DeepmdForce(model, sym, charge=charge, multiplicity=mult, periodic=periodic)
