"""运行中把 MOLINKForce 的一个模块换成另一个(2026-12-23;docs/DESIGN_2026-12-23_REPLACE_MODULE.md)。

  replace_module(context, force, 0, model_dir="/…/new_model")             # jax_mlp:换模型(重新导出的、精度不同的……)
  replace_module(context, force, 0, library="/…/libmolink_x.so", config={…})  # 任何 C ABI 模块:换库或配置

force 是 System 里的那个 MOLINKForce(molinkforce.MOLINKForce.cast(system.getForce(i)))。
步骤:建新实例并核对 → 替换 → 用当前坐标试算一次(能量、力有限,模块状态正常)。任何一步失败都换回旧的并抛 ReplaceError。
只观测的模块平时不执行:它自己被换,或它(直接、间接)读被换模块的输出时,再用 observe() 试算一次,查它们的能量和力。
沿用 Force 的声明:全局参数、每粒子参数、表、邻居表、权重、共享缓冲。新模型的 cutoff 不能大于原来邻居表的(模块自己会拒绝)。
模块实例的内部状态(molink.forces.lifecycle):旧模块有状态时交给新模块,新模块不接受就不换;state="fresh" 时丢掉旧状态从头开始。
试算不留痕迹:算完各模块的状态放回试算之前;换不成时旧模块连同它的状态一起回来。什么时候换、换成什么由调用方决定。
几个 Context 共用一个 Force 时只换给出的这个 Context,换回的也是它自己原来的模块。
"""
from __future__ import annotations

import json
import os

from molink.forces import lifecycle


class ReplaceError(RuntimeError):
    pass


def _meta_differences(old: dict, new: dict) -> list:
    """Force 的声明按旧模型写好了:这些不同时换不了。"""
    out = []
    for k in ("form", "n_atoms", "periodic", "globals"):
        a, b = old.get(k) or None, new.get(k) or None
        if a != b:
            out.append(f"{k} {a!r} -> {b!r}")
    if (old.get("region") or {}) != (new.get("region") or {}):
        out.append("region")
    lack = sorted(set(old.get("quantities") or []) - set(new.get("quantities") or []))
    if lack:
        out.append(f"exported without {', '.join(lack)}")
    return out


def _observed_after(force, module: int) -> list:
    """换了 module 之后结果会变的只观测模块:它自己,以及直接、间接读它输出的。"""
    K = range(force.getNumModules())
    hit, new = {module}, {module}
    while new:
        bufs = {b for m in new for b in force.getModuleOutputs(m)}
        new = {m for m in K if m not in hit and bufs & set(force.getModuleInputs(m))}
        hit |= new
    return [m for m in sorted(hit) if force.getModuleObserveOnly(m)]


def replace_module(context, force, module: int = 0, library: str | None = None, config: dict | None = None, model_dir: str | None = None,
                   trial: bool = True, state: str = "carry") -> dict:
    """返回 {"module", "old", "new", "old_status", "generation", "state"};state = 交给新模块的状态的格式(没有为 None);old_status 非空 = 旧模块换下时已经有错误,自上次检查以来的结果不可信。"""
    import numpy as np
    if not hasattr(force, "replaceModule"):
        raise ReplaceError("this MOLINKForce build has no replaceModule (needs a build of 2026-12-23 or later)")
    if state not in ("carry", "fresh"):
        raise ValueError(f"replace_module: state must be carry or fresh; got {state!r}")
    now = lifecycle.identity(force, context, module)   # 这个 Context 在用的,不是 Force 上最后写的
    old_lib, old_text = now["library"], now["config"]
    old = json.loads(old_text) if old_text.strip() else {}
    if model_dir is not None:
        if config is not None:
            raise ValueError("replace_module: give model_dir or config, not both")
        if "meta" not in old or "executable" not in old:
            raise ValueError(f"replace_module: module {module} is not a jax_mlp model; use library / config")
        from molink.jaxmlp.force import read_meta
        diff = _meta_differences(read_meta(os.path.dirname(old["meta"])), read_meta(model_dir))
        if diff:
            raise ReplaceError(f"{model_dir} does not fit where module {module} is used: " + "; ".join(diff))
        d = os.path.abspath(model_dir)
        config = {**old, "executable": os.path.join(d, "model.pjrt"), "meta": os.path.join(d, "meta.json")}
        from molink.jaxmlp import vendor
        vendor.warn(d)
    elif config is None:
        if library is None:
            raise ValueError("replace_module: nothing to replace: give library, config or model_dir")
        config = old
    if "tag" in old:   # 提交前检查按 tag 找这个 Context 的实例
        config = {**config, "tag": old["tag"]}
    library = os.path.abspath(library) if library else old_lib
    if library != old_lib and "tag" in config:
        from molink.forces.entries.module_graph import _check_kind
        if _check_kind(library) == "jax":
            from molink.jaxmlp.force import register_overflow_check
            register_overflow_check(library, tag=config["tag"])
    text = json.dumps(config)
    fmt = force.getModuleStateFormat(context, module) if hasattr(force, "getModuleStateFormat") else ""
    before, data = lifecycle.save(context), force.getModuleState(context, module) if fmt else None

    def back():
        force.replaceModule(context, module, old_lib, old_text)
        if before:
            lifecycle.load(context, before)
    try:
        status = force.replaceModule(context, module, library, text)
    except Exception as e:  # noqa: BLE001 - SWIG raises OpenMMException as Exception;旧模块没动
        raise ReplaceError(f"module {module} was not replaced (the old one keeps running): {e}") from None
    if fmt and state == "carry":
        try:
            force.setModuleState(context, module, fmt, data)
        except Exception as e:  # noqa: BLE001
            back()
            raise ReplaceError(f"module {module}: the new one does not take the state {fmt!r} of the old one, the old one is back "
                               f"(state=\"fresh\" starts the new one without it): {e}") from None
    if trial:
        snapshot = lifecycle.save(context)
        try:
            st = context.getState(getEnergy=True, getForces=True, groups=1 << force.getForceGroup())
            E = [e for m, e in enumerate(force.getModuleEnergies(context)) if m == module and not (force.getModuleObserveOnly(m) or not force.getModuleProducesForces(m))]
            if not np.isfinite(st.getPotentialEnergy()._value) or not np.isfinite(np.asarray(st.getForces(asNumpy=True)._value)).all() or not np.isfinite(E).all():
                raise RuntimeError("energy or forces are not finite")
            watched = _observed_after(force, module)
            if watched:
                force.observe(context)
                E = force.getModuleEnergies(context)
                for m in [m for m in watched if force.getModuleProducesForces(m)]:
                    if not np.isfinite(E[m]) or not np.isfinite(force.getModuleForces(context, m)).all():
                        raise RuntimeError(f"energy or forces of the observe-only module {m} are not finite")
            force.checkModuleStatuses(context)
            if snapshot:
                lifecycle.load(context, snapshot)
        except Exception as e:  # noqa: BLE001
            back()
            raise ReplaceError(f"module {module}: the new one failed on the current coordinates, the old one is back: {e}") from None
    return {"module": module, "old": {"library": old_lib, "config": old}, "new": {"library": library, "config": config}, "old_status": status,
            "generation": lifecycle.identity(force, context, module)["generation"], "state": fmt if fmt and state == "carry" else None}
