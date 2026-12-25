"""运行时实际加载了什么（2026-12-16；docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md 底座 TODO P1.4）。

loaded_identity(context) 从建好的 Context 里读：平台与它的属性（CUDA 下有 DeviceName、DeviceIndex、Precision……）、
OpenMM 版本，以及 System 里每个 MOLINKForce 的后端、各模块实际加载的库（路径、大小、mtime）、库里有没有已知的
安全检查导出（jax_mlp 的容量溢出检查、KERNELCRAFT 的设备错误检查、create 失败说明），还有 molinkforce 绑定与
插件目录。`molink run` 把它写进 run.json；HamiltonianIR 准入把准入时的那份记进报告（登记里是 recorded 类：
变化只提示，不拦——拦不拦由登记的 blocking 字段决定，见 physics/hamiltonianir 的 registry.py）。
diff_loaded(old, new) 列出两份之间的不同（库、导出、平台、设备、精度），给运行前对照准入时的记录用。
"""
from __future__ import annotations

import ctypes
import os

KNOWN_EXPORTS = ("molink_jax_mlp_check_overflow", "molink_kc_check_device_error", "molink_kc_check_device_error_tag",
                 "molink_module_create_error")


def _lib_info(path: str) -> dict:
    out = {"library": os.path.abspath(path) if path else path}
    if path and os.path.isfile(path):
        st = os.stat(path)
        out.update(size=st.st_size, mtime_ns=st.st_mtime_ns)
        try:
            lib = ctypes.CDLL(os.path.abspath(path))  # 已被插件加载的同一份(同路径只装一次)
            out["exports"] = {s: hasattr(lib, s) for s in KNOWN_EXPORTS}
        except OSError as e:
            out["exports_error"] = str(e)
    return out


def loaded_identity(context) -> dict:
    import openmm as mm

    from molink.forces import lifecycle
    platform = context.getPlatform()
    props = {}
    for name in platform.getPropertyNames():
        try:
            props[name] = platform.getPropertyValue(context, name)
        except Exception:  # noqa: BLE001 - property not readable on this platform
            pass
    out = {"platform": platform.getName(), "properties": props, "openmm": mm.version.full_version,
           "plugin_dir": os.environ.get("OPENMM_KOKKOS_PLUGIN_DIR"), "forces": []}
    try:
        import molinkforce
    except Exception:  # noqa: BLE001
        return out
    out["molinkforce_binding"] = os.path.abspath(getattr(molinkforce, "__file__", "") or "")
    system = context.getSystem()
    for i in range(system.getNumForces()):
        f = system.getForce(i)
        if not molinkforce.MOLINKForce.isinstance(f):
            continue
        f = molinkforce.MOLINKForce.cast(f)
        mods = [_lib_info(lifecycle.identity(f, context, k)["library"]) for k in range(f.getNumModules())]
        out["forces"].append({"index": i, "type": "MOLINKForce", "backend": f.getBackend(),
                              "force_group": f.getForceGroup(), "modules": mods})
    return out


def diff_loaded(old: dict, new: dict) -> list:
    """old / new 来自 loaded_identity;返回 ["字段: 旧 -> 新", ...]。mtime 不比(重编译同一份源码也会变,看 size 与导出)。"""
    diffs = []
    for k in ("platform", "openmm", "plugin_dir", "molinkforce_binding"):
        if old.get(k) != new.get(k):
            diffs.append(f"{k}: {old.get(k)!r} -> {new.get(k)!r}")
    for k in ("DeviceName", "Precision", "DeviceIndex"):
        a, b = (old.get("properties") or {}).get(k), (new.get("properties") or {}).get(k)
        if a != b:
            diffs.append(f"properties.{k}: {a!r} -> {b!r}")
    of, nf = old.get("forces") or [], new.get("forces") or []
    if len(of) != len(nf):
        diffs.append(f"MOLINKForce count: {len(of)} -> {len(nf)}")
    for a, b in zip(of, nf):
        for j, (ma, mb) in enumerate(zip(a.get("modules") or [], b.get("modules") or [])):
            for k in ("library", "size"):
                if ma.get(k) != mb.get(k):
                    diffs.append(f"force {b.get('index')} module {j} {k}: {ma.get(k)!r} -> {mb.get(k)!r}")
            if ma.get("exports") != mb.get("exports"):
                diffs.append(f"force {b.get('index')} module {j} exports: {ma.get('exports')} -> {mb.get('exports')}")
    return diffs
