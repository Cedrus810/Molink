"""几个 C ABI 模块组成的计算图作为 `openmm_force` force_provider 的 builder(2026-12-16;docs/MODULE_DATAFLOW_DESIGN.md,
P3.1–P3.3、P3.7;用户:"同意吧 继续往下干")。

实例配置(JSON / dict;不认识的键报错):
  shared_buffers      [{"name": ..., "dtype": "float32" | "float64" | "int32" | "uint8", "count": <int> | {"per_atom": k}}]
                      runtime 持有的设备缓冲;{"per_atom": k} = k × System 原子数
  modules             [{"library": <.so 路径>, "config": <dict 或 JSON 文本>, "inputs": [缓冲名], "outputs": [缓冲名],
                        "produces_forces": true | false, "globals": {全局参数名: 初值},
                        "neighbor_lists": [{"name": ..., "group_a": "all" | [原子], "group_b": [原子](缺省 []),
                                            "d_max": nm, "capacity": 对数(可选)}]}]
                      (至少一个;第一个是模块 0)。outputs:每次 enqueue 写满;inputs:读同一次力评估里生产者写的值;
                      produces_forces = false 的模块只产出中间量(不绑定 forces / energy)
  concurrent_modules  可选 bool:MOLINKForce.setConcurrentModules(每个模块自己的 stream,按依赖图用 event 同步,P3.3)
  async_execution     可选 bool:MOLINKForce.setAsyncExecution
  force_group、admission  由 molink.forces.attach / `molink run` 处理
依赖图的合法性(缺生产者、两个生产者、环……)由 MOLINKForce.getModuleOrder 在 build 时检查,不合法抛 ValueError;
共享缓冲的语义契约(cutoff、周期、原子集合……,模块经 molink_module_buffer_contract 自报)在建 Context 时由插件逐项比对
(docs/MODULE_DATAFLOW_DESIGN.md §9)。
提交前检查(P3.8):模块库导出 molink_jax_mlp_check_overflow_tag / molink_kc_check_device_error_tag 时,builder 给该模块的
config 补一个 "tag"(没有才补),并把检查按这个 tag 登记进 molink.runtime.commit_checks(同 JaxForce / kernelcraft_region)。
MOLINKForce 插件:PYTHONPATH 里能 import molinkforce(带 addSharedBuffer 的构建,2026-12-16 之后),
OPENMM_KOKKOS_PLUGIN_DIR 指向插件目录(同 molink.jaxmlp.force)。
"""
from __future__ import annotations

import ctypes
import json
import os
import uuid

_DTYPES = ("float32", "float64", "int32", "uint8")
_TOP = {"shared_buffers", "modules", "concurrent_modules", "async_execution", "force_group", "admission"}
_MOD = {"library", "config", "inputs", "outputs", "produces_forces", "globals", "neighbor_lists"}
_NL = {"name", "group_a", "group_b", "d_max", "capacity"}
# 模块库导出的按 tag 检查 -> 登记函数(P3.8)
_CHECKS = (("molink_jax_mlp_check_overflow_tag", "jax"), ("molink_kc_check_device_error_tag", "kc"))


def _atoms(v, n, what):
    if v == "all":
        return list(range(n))
    if not isinstance(v, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in v):
        raise ValueError(f"module_graph: {what} must be \"all\" or a list of atom indices; got {v!r}")
    return list(v)


def parse(instance: dict, n_atoms: int) -> dict:
    """实例 → {"shared": [(name, dtype, count)], "modules": [...]}(只查格式;图与语义在 MOLINKForce 里查)。"""
    if not isinstance(instance, dict):
        raise ValueError("module_graph: instance must be a mapping")
    unknown = sorted(set(instance) - _TOP)
    if unknown:
        raise ValueError(f"module_graph: unknown instance keys {unknown} (known: {sorted(_TOP)})")
    mods = instance.get("modules")
    if not isinstance(mods, list) or not mods:
        raise ValueError("module_graph: instance 'modules' (a non-empty list) is required")
    shared = []
    for b in instance.get("shared_buffers") or []:
        if not isinstance(b, dict) or not isinstance(b.get("name"), str) or b.get("dtype") not in _DTYPES:
            raise ValueError(f"module_graph: shared buffer needs a name and dtype in {_DTYPES}; got {b!r}")
        c = b.get("count")
        if isinstance(c, dict) and set(c) == {"per_atom"} and isinstance(c["per_atom"], int) and c["per_atom"] >= 1:
            c = c["per_atom"] * int(n_atoms)
        if not isinstance(c, int) or isinstance(c, bool) or c < 1:
            raise ValueError(f"module_graph: shared buffer {b['name']!r}: count must be an int >= 1 or "
                             f"{{\"per_atom\": k}}; got {b.get('count')!r}")
        shared.append((b["name"], b["dtype"], c))
    for key in ("concurrent_modules", "async_execution"):
        if key in instance and not isinstance(instance[key], bool):
            raise ValueError(f"module_graph: {key} must be true or false; got {instance[key]!r}")
    out = []
    for k, m in enumerate(mods):
        if not isinstance(m, dict) or not isinstance(m.get("library"), str) or not m["library"]:
            raise ValueError(f"module_graph: module {k} needs 'library' (path of the module .so); got {m!r}")
        unknown = sorted(set(m) - _MOD)
        if unknown:
            raise ValueError(f"module_graph: module {k}: unknown keys {unknown} (known: {sorted(_MOD)})")
        cfg = m.get("config", {})
        if isinstance(cfg, str):
            try:
                cfg = json.loads(cfg) if cfg.strip() else {}
            except ValueError as e:
                raise ValueError(f"module_graph: module {k}: config is not JSON ({e})") from None
        if not isinstance(cfg, dict):
            raise ValueError(f"module_graph: module {k}: config must be a JSON object; got {cfg!r}")
        lists = []
        for nl in m.get("neighbor_lists") or []:
            if not isinstance(nl, dict) or set(nl) - _NL or not isinstance(nl.get("name"), str) or "group_a" not in nl:
                raise ValueError(f"module_graph: module {k}: neighbor list needs name, group_a, d_max "
                                 f"(keys {sorted(_NL)}); got {nl!r}")
            d = nl.get("d_max")
            if not isinstance(d, (int, float)) or isinstance(d, bool) or not d > 0:
                raise ValueError(f"module_graph: module {k}: neighbor list {nl['name']!r} needs d_max > 0; got {d!r}")
            lists.append({"name": nl["name"], "a": _atoms(nl["group_a"], n_atoms, "group_a"),
                          "b": _atoms(nl.get("group_b", []), n_atoms, "group_b"), "d_max": float(d),
                          "capacity": int(nl.get("capacity", 0))})
        out.append({"library": os.path.abspath(m["library"]), "config": cfg,
                    "inputs": list(m.get("inputs") or []), "outputs": list(m.get("outputs") or []),
                    "produces_forces": bool(m.get("produces_forces", True)),
                    "globals": dict(m.get("globals") or {}), "neighbor_lists": lists})
    return {"shared": shared, "modules": out}


def _check_kind(library: str):
    """模块库导出的按 tag 提交前检查(没有返回 None)。同一路径的 .so 进程里只装一次。"""
    try:
        lib = ctypes.CDLL(library)
    except OSError:
        return None  # 打不开由插件在建 Context 时报(带 dlerror)
    for sym, kind in _CHECKS:
        if hasattr(lib, sym):
            return kind
    return None


def build(instance: dict, system):
    g = parse(instance, system.getNumParticles())
    from molink.jaxmlp.force import _load_plugins
    _load_plugins()
    import molinkforce
    f = molinkforce.MOLINKForce("abi.module")
    if not hasattr(f, "addSharedBuffer"):
        raise ValueError("module_graph: this MOLINKForce build has no addSharedBuffer (needs a build of 2026-12-16 or "
                         "later, docs/MODULE_DATAFLOW_DESIGN.md)")
    if instance.get("async_execution") is not None:
        f.setAsyncExecution(bool(instance["async_execution"]))
    if instance.get("concurrent_modules") is not None:
        f.setConcurrentModules(bool(instance["concurrent_modules"]))
    checks = []
    for k, m in enumerate(g["modules"]):
        kind = _check_kind(m["library"])
        if kind is not None and not m["config"].get("tag"):
            m["config"]["tag"] = f"mg-{uuid.uuid4().hex[:12]}"   # 这个实例自己的检查作用域
        cfg = json.dumps(m["config"])
        if k == 0:
            f.setModuleLibrary(m["library"])
            f.setModuleConfig(cfg)
        else:
            idx = f.addModule(m["library"], cfg)
            if idx != k:
                raise ValueError(f"module_graph: MOLINKForce.addModule returned {idx} for module {k} (internal error)")
        for name, v in m["globals"].items():
            f.addGlobalParameter(name, float(v), k)
        for nl in m["neighbor_lists"]:
            li = f.addNeighborList(nl["name"], nl["a"], nl["b"], nl["d_max"], k)
            if nl["capacity"]:
                f.setNeighborListInitialCapacity(li, nl["capacity"], k)
        if kind is not None:
            checks.append((kind, m["library"], m["config"]["tag"]))
    try:
        for name, dtype, count in g["shared"]:
            f.addSharedBuffer(name, dtype, count)
        for k, m in enumerate(g["modules"]):
            for b in m["outputs"]:
                f.addModuleOutput(b, k)
            for b in m["inputs"]:
                f.addModuleInput(b, k)
            f.setModuleProducesForces(k, m["produces_forces"])
        f.getModuleOrder()   # 图的合法性:在建 Context 之前报错
    except Exception as e:  # noqa: BLE001 - MOLINKForce raises OpenMMException (Exception in SWIG)
        raise ValueError(f"module_graph: {e}") from None
    for kind, lib, tag in checks:  # P3.8:按 tag 登记,只属于带这个 tag 的 Context
        if kind == "jax":
            from molink.jaxmlp.force import register_overflow_check
            register_overflow_check(lib, tag=tag)
        else:
            from molink.forces.entries.kernelcraft_region import _kernelcraft
            _kernelcraft().register_commit_check(lib, tag=tag)
    return [f]
