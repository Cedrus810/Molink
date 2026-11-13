"""OperatorNode / BufferView 构造(06 §1.2/§1.3)。

exec 常量(01 §7):inlineable/capturable V0 恒 False、deterministic_level 恒
"run_to_run";is_capturable 命名对齐 ARCH §6.2 Task 字段。V1+ 预留字段位以
None 显式占位,保证 dump 形状稳定(01 §7"只留字段形状,不实现")。
"""
from __future__ import annotations

VIEW_MODES = ("read", "write", "zero", "atomic_add", "reduce")

DOMAINS = ("PerParticle", "PerBond", "PerPair", "Global")

KINDS = ("force_provider", "observer", "integrate")


def make_view(inst, mode, range_="full"):
    if mode not in VIEW_MODES:
        raise ValueError(f"非法 view mode:{mode!r}")
    return {"instance": inst, "mode": mode, "range": range_}  # V0 恒全量


def make_operator(idx, name, type_, kind, elaborated, params, domain,
                  inputs, outputs, effects, accumulation, energy_scratch=None):
    if kind not in KINDS:
        raise ValueError(f"非法 kind:{kind!r}")
    if domain not in DOMAINS:
        raise ValueError(f"非法 domain:{domain!r}")
    return {
        # idx=None:占位(elaborate 建节点后再按 06 §0 规则统一编号)
        "id": (f"op-{idx:04d}" if idx is not None else None),
        "name": name,
        "type": type_,
        "kind": kind,
        "elaborated": bool(elaborated),
        "params": params,
        "domain": domain,
        "inputs": list(inputs),
        "outputs": list(outputs),
        "effects": list(effects),
        "accumulation": accumulation,
        "exec": {"inlineable": False, "capturable": False,
                 "deterministic_level": "run_to_run"},   # V0 常量(01 §7)
        "kernel_binding": {"symbol": None, "arch": None},  # 批次 3 填;批次 1 空置
        "energy_scratch": energy_scratch,
        # V1+ 预留字段位(01 §7;V0 恒 None,不消费)
        "guards": None,
        "module_ref": None,
        "profiling_id": None,
        "cost_model": None,
        "is_capturable": None,
    }
