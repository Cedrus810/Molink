"""每个 Context 正在用的模块:身份与内部状态(2026-12-23;docs/DESIGN_2026-12-23_MODULE_LIFECYCLE.md)。

  identity(force, context, m)   {"library", "config", "generation"}:这个 Context 里模块 m 的实例。几个 Context 共用一个 Force 时,
                                replaceModule 只换一个 Context,force.getModuleConfig 是最后写进 Force 的,不能拿来判断别的 Context 在用什么
  save(context) -> bytes        全部模块实例的内部状态(没有时 b"");load(context, data) 放回去。与 context.createCheckpoint 一起存、一起读
有状态的模块:导出 molink_module_state_format / save_state / load_state(abi.h,minor 3;SDK 的 Module::state_format 等)。
`molink run` 自动存取(modules_<step>.npz)。
"""
from __future__ import annotations

import io
import json


def identity(force, context, module: int) -> dict:
    """2026-12-23 c 之前的插件没有 generation:取 Force 上写的(几个 Context 共用一个 Force 且换过模块时不准),generation 为 None。"""
    info = json.loads(force.getModuleInfo(context, module)) if hasattr(force, "getModuleStateFormat") else {}
    if "generation" in info:
        return {k: info[k] for k in ("library", "config", "generation")}
    return {"library": force.getModuleLibrary(module), "config": force.getModuleConfig(module), "generation": None}


def _modules(context):
    """[(Force 在 System 里的下标, force, 模块)],只含插件能存取状态的。"""
    try:
        import molinkforce
    except ImportError:
        return []
    out, system = [], context.getSystem()
    for i in range(system.getNumForces()):
        if molinkforce.MOLINKForce.isinstance(system.getForce(i)):
            f = molinkforce.MOLINKForce.cast(system.getForce(i))
            if hasattr(f, "getModuleStateFormat"):
                out += [(i, f, m) for m in range(f.getNumModules())]
    return out


def save(context) -> bytes:
    import numpy as np
    arrays = {}
    for i, f, m in _modules(context):
        fmt = f.getModuleStateFormat(context, m)
        if fmt:
            arrays[f"{i}/{m}/format"] = np.array(fmt)
            arrays[f"{i}/{m}/data"] = np.frombuffer(f.getModuleState(context, m), dtype=np.uint8)
    if not arrays:
        return b""
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def load(context, data: bytes) -> list:
    """放回 save 的结果,返回 [(Force 下标, 模块, 格式)]。存的与现在有状态的模块对不上、或模块不接受时抛 ValueError。"""
    import numpy as np
    saved = {}
    if data:
        with np.load(io.BytesIO(data)) as z:
            for k in z.files:
                i, m, what = k.split("/")
                saved.setdefault((int(i), int(m)), {})[what] = z[k]
    have = {(i, m): f for i, f, m in _modules(context)}
    now = {k for k, f in have.items() if f.getModuleStateFormat(context, k[1])}
    if set(saved) != now:
        raise ValueError(f"module states: saved for (force, module) {sorted(saved)}, but the modules that keep a state now are {sorted(now)}")
    for (i, m), s in sorted(saved.items()):
        try:
            have[i, m].setModuleState(context, m, str(s["format"]), s["data"].tobytes())
        except Exception as e:  # noqa: BLE001 - SWIG raises OpenMMException as Exception
            raise ValueError(f"module states: force {i} module {m}: {e}") from None
    return [(i, m, str(s["format"])) for (i, m), s in sorted(saved.items())]
