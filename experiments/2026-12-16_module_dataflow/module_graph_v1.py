"""几个 C ABI 模块组成的计算图作为 `openmm_force` force_provider 的 builder(2026-12-16;docs/MODULE_DATAFLOW_DESIGN.md,
P3.1 / P3.2;用户:"同意吧 继续往下干")。

实例配置(JSON / dict):
  shared_buffers  [{"name": ..., "dtype": "float32" | "float64" | "int32" | "uint8", "count": <int> | {"per_atom": k}}]
                  runtime 持有的设备缓冲;{"per_atom": k} = k × System 原子数
  modules         [{"library": <.so 路径>, "config": <dict 或 JSON 文本>, "inputs": [缓冲名], "outputs": [缓冲名],
                    "produces_forces": true | false, "globals": {全局参数名: 初值}}](至少一个;第一个是模块 0)
                  outputs:每次 enqueue 写满;inputs:读同一次力评估里生产者写的值;produces_forces = false 的模块
                  只产出中间量(不绑定 forces / energy)
  async_execution 可选 bool:MOLINKForce.setAsyncExecution
  force_group     由 molink.forces.attach 处理
依赖图的合法性(缺生产者、两个生产者、环……)由 MOLINKForce.getModuleOrder 检查,build 时调用,不合法抛 ValueError。
MOLINKForce 插件:PYTHONPATH 里能 import molinkforce(带 addSharedBuffer 的构建,2026-12-16 之后),
OPENMM_KOKKOS_PLUGIN_DIR 指向插件目录(同 molink.jaxmlp.force)。
"""
from __future__ import annotations

import json
import os

_DTYPES = ("float32", "float64", "int32", "uint8")


def parse(instance: dict, n_atoms: int) -> dict:
    """实例 → {"shared": [(name, dtype, count)], "modules": [...]}(只查格式;图的合法性在 MOLINKForce 里查)。"""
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
    out = []
    for k, m in enumerate(mods):
        if not isinstance(m, dict) or not isinstance(m.get("library"), str) or not m["library"]:
            raise ValueError(f"module_graph: module {k} needs 'library' (path of the module .so); got {m!r}")
        cfg = m.get("config", {})
        cfg = cfg if isinstance(cfg, str) else json.dumps(cfg)
        unknown = sorted(set(m) - {"library", "config", "inputs", "outputs", "produces_forces", "globals"})
        if unknown:
            raise ValueError(f"module_graph: module {k}: unknown keys {unknown}")
        out.append({"library": os.path.abspath(m["library"]), "config": cfg,
                    "inputs": list(m.get("inputs") or []), "outputs": list(m.get("outputs") or []),
                    "produces_forces": bool(m.get("produces_forces", True)),
                    "globals": dict(m.get("globals") or {})})
    return {"shared": shared, "modules": out}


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
    for k, m in enumerate(g["modules"]):
        if k == 0:
            f.setModuleLibrary(m["library"])
            f.setModuleConfig(m["config"])
        else:
            assert f.addModule(m["library"], m["config"]) == k
        for name, v in m["globals"].items():
            f.addGlobalParameter(name, float(v), k)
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
    return [f]
