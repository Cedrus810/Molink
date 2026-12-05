"""`adapter.type: openmm_force` 的 force_provider 接入（CONTRACT v0.2 §3.7）。

契约：模块提供一个 builder，返回若干 OpenMM Force 对象；runtime 把它们加进 System，力由 OpenMM 算（Opaque，
不参与 kernel 级重排）。builder 写在 manifest 的 `adapter.options.builder: "module:attr"`（同契约 §4.2 的写法）。

builder 签名：`build(instance: dict, system: openmm.System) -> Force | list[Force]`
  - instance 是实例配置（这一份 Force 具体算什么：模型文件、原子、电荷……），runtime 不解析，原样交给 builder；
  - system 只读使用（builder 可以据此核对原子数、周期性），builder 不要自己 addForce。
runtime 做的事：manifest 校验（kind 必须是 force_provider、adapter 必须是 openmm_force）、解析 builder、核对返回值类型、
按实例的 `force_group`（可选，0–31）设组、addForce，返回新 Force 在 System 里的下标。

用户 2026-11-19："那么 就是直接给人家直接接molink 里面也是可以的"；"先这么走"；对"要我开始写 DeepmdForce 接入 MOLINK 的那一层吗？"答"可以"。
`import molink` 保持轻量：本模块只在调用时才 import openmm。
"""
from __future__ import annotations

import importlib

__all__ = ["OpenMMForceAdapterError", "resolve_builder", "attach"]


class OpenMMForceAdapterError(ValueError):
    """manifest / 实例 / builder 返回值不合规。"""


def resolve_builder(manifest: dict):
    """按 `adapter.options.builder`（"module:attr"）取 builder。"""
    adapter = manifest.get("adapter") or {}
    if adapter.get("type") != "openmm_force":
        raise OpenMMForceAdapterError(f"adapter.type is {adapter.get('type')!r}, expected 'openmm_force'")
    spec = (adapter.get("options") or {}).get("builder")
    if not isinstance(spec, str) or spec.count(":") != 1:
        raise OpenMMForceAdapterError("adapter.options.builder must be 'module:attr' (CONTRACT v0.2 §4.2)")
    mod, attr = spec.split(":")
    try:
        fn = getattr(importlib.import_module(mod), attr)
    except (ImportError, AttributeError) as e:
        raise OpenMMForceAdapterError(f"cannot resolve builder {spec!r}: {e}") from e
    if not callable(fn):
        raise OpenMMForceAdapterError(f"builder {spec!r} is not callable")
    return fn


def attach(system, manifest: dict, instance: dict, validate: bool = True) -> list[int]:
    """校验 manifest、调用 builder、把返回的 Force 加进 system。返回这些 Force 在 system 里的下标。"""
    import openmm as mm

    if validate:
        from molink.manifest import validate_manifest
        res = validate_manifest(manifest, subject=str(manifest.get("name", "")))
        if not res.ok:
            raise OpenMMForceAdapterError(res.summary())
    if manifest.get("kind") != "force_provider":
        raise OpenMMForceAdapterError(f"kind is {manifest.get('kind')!r}; attach() handles force_provider only")
    if not isinstance(instance, dict):
        raise OpenMMForceAdapterError("instance config must be a mapping")
    group = instance.get("force_group")
    if group is not None and not (isinstance(group, int) and not isinstance(group, bool) and 0 <= group <= 31):
        raise OpenMMForceAdapterError(f"instance force_group {group!r} must be an integer in [0, 31]")
    out = resolve_builder(manifest)(instance, system)
    forces = list(out) if isinstance(out, (list, tuple)) else [out]
    if not forces:
        raise OpenMMForceAdapterError("builder returned no Force")
    for f in forces:
        if not isinstance(f, mm.Force):
            raise OpenMMForceAdapterError(f"builder returned {type(f).__name__}, not an openmm.Force")
    idx = []
    for f in forces:
        if group is not None:
            f.setForceGroup(group)
        idx.append(system.addForce(f))
    return idx
