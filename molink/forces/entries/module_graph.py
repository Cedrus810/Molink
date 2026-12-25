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
  report_virial、report_atom_energies  可选 bool:要求每个给力的模块另写维里 / 每原子能量
                      (MOLINKForce.setReportVirial / setReportAtomEnergies;模块没声明能给时建 Context 报错)
  derivatives         可选 [Context 参数名…]:MOLINKForce.addEnergyParameterDerivative,getState(getParameterDerivatives=True) 里有 dU/dλ
                      (docs/DESIGN_2026-12-23_PARAMETER_DERIVATIVES.md;λ 是模块自己的全局参数时,模块要能写 parameter_derivatives)
  profiling           可选 bool:每个模块的 GPU 计时(MOLINKForce.setProfiling;`molink run` 结束时写 timings.json,
                      自己的脚本用 molink.forces.timings.collect(context))
  statistics          可选 [{"name": ..., "terms": [[模块下标…], …]}](至少 2 个 term):各 term 的力(所列模块之和,不乘权重)的每原子
                      分歧与平均,只在 MOLINKForce.observe(context) 时算;读数用 molink.forces.hamiltonian.observe
  模块还可以带每粒子参数和表(2026-12-23;模块在 "particle_params"、"tables" 缓冲里读到,都是 float64):
    per_particle    {"names": [参数名…], "values": N×P 的列表,或 .npy 路径}:每个 System 原子一行,列的顺序同 names
    tables          [{"name": ..., "values": 任意维的列表,或 .npy 路径}…]:形状就是数组的形状,行优先
  模块另有两个可选键(docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md):
    weight            数,或 {"parameter": Context 参数名, "default": 初值, "scale": 常数因子(缺省 1)}:E、F 乘这个权重(不依赖坐标)
    observe_only      true:只在 observe(context) 时执行,不进合力
  force_group、admission  由 molink.forces.attach / `molink run` 处理
依赖图的合法性(缺生产者、两个生产者、环……)由 MOLINKForce.getModuleOrder 在 build 时检查,不合法抛 ValueError;
共享缓冲的语义契约(cutoff、周期、原子集合……,模块经 molink_module_buffer_contract 自报)在建 Context 时由插件逐项比对
(docs/MODULE_DATAFLOW_DESIGN.md §9)。
提交前检查:导出 molink_module_check_status 的模块由插件统一检查(molink.runtime.commit_checks,2026-12-22),这里不用管。
旧模块库(P3.8):导出 molink_jax_mlp_check_overflow_tag / molink_kc_check_device_error_tag 时,builder 给该模块的
config 补一个 "tag"(没有才补),并把检查按这个 tag 登记进 molink.runtime.commit_checks(同 JaxForce / kernelcraft_region)。
MOLINKForce 插件:PYTHONPATH 里能 import molinkforce(带 addSharedBuffer 的构建,2026-12-16 之后),
OPENMM_KOKKOS_PLUGIN_DIR 指向插件目录(同 molink.jaxmlp.force)。
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import uuid

_DTYPES = ("float32", "float64", "int32", "uint8")
_TOP = {"shared_buffers", "modules", "concurrent_modules", "async_execution", "force_group", "admission",
        "report_virial", "report_atom_energies", "profiling", "statistics", "derivatives"}
_MOD = {"library", "config", "inputs", "outputs", "produces_forces", "globals", "neighbor_lists", "weight", "observe_only",
        "per_particle", "tables"}
_NL = {"name", "group_a", "group_b", "d_max", "capacity"}
# 模块库导出的按 tag 检查 -> 登记函数(P3.8)
_CHECKS = (("molink_jax_mlp_check_overflow_tag", "jax"), ("molink_kc_check_device_error_tag", "kc"))


def _atoms(v, n, what):
    if v == "all":
        return list(range(n))
    if not isinstance(v, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in v):
        raise ValueError(f"module_graph: {what} must be \"all\" or a list of atom indices; got {v!r}")
    return list(v)


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def parse_weight(w, what: str) -> tuple:
    """权重配置 → (常数, 参数名或 "", 参数初值)。"""
    if w is None:
        return 1.0, "", 1.0
    if _num(w):
        return float(w), "", 1.0
    if isinstance(w, dict) and {"parameter", "default"} <= set(w) <= {"parameter", "default", "scale"} and isinstance(w["parameter"], str) \
            and w["parameter"] and _num(w["default"]) and _num(w.get("scale", 1.0)):
        return float(w.get("scale", 1.0)), w["parameter"], float(w["default"])
    raise ValueError(f"{what}: weight must be a finite number or {{\"parameter\": name, \"default\": x, \"scale\": 1}}; got {w!r}")


def _array(v, what):
    """列表或 .npy 路径 → float64 数组;要是有限数。"""
    import numpy as np
    try:
        a = np.asarray(np.load(v) if isinstance(v, str) else v, dtype=np.float64)
    except (OSError, ValueError, TypeError) as e:
        raise ValueError(f"module_graph: {what}: values must be a rectangular list of numbers or the path of a .npy file ({e})") from None
    if a.size == 0 or a.ndim == 0 or not np.isfinite(a).all():
        raise ValueError(f"module_graph: {what}: values must be a non-empty array of finite numbers; got shape {a.shape}")
    return a


def _data(m, k, n_atoms) -> tuple:
    """模块 k 的 per_particle、tables → ((名字表, N×P 数组) 或 None, [(表名, 数组)…])。"""
    p, tables, what = m.get("per_particle"), [], f"module {k}"
    if p is not None:
        if not isinstance(p, dict) or set(p) != {"names", "values"} or not isinstance(p["names"], list) or not p["names"] \
                or not all(isinstance(n, str) and n for n in p["names"]) or len(set(p["names"])) != len(p["names"]):
            raise ValueError(f"module_graph: {what}: per_particle needs names (a list of different names) and values")
        a = _array(p["values"], f"{what}: per_particle")
        if a.shape != (n_atoms, len(p["names"])):
            raise ValueError(f"module_graph: {what}: per_particle values must be {n_atoms} atoms x {len(p['names'])} parameters; got {a.shape}")
        p = (list(p["names"]), a)
    if not isinstance(m.get("tables", []), list):
        raise ValueError(f"module_graph: {what}: tables must be a list")
    for t in m.get("tables", []):
        if not isinstance(t, dict) or set(t) != {"name", "values"} or not isinstance(t["name"], str) or t["name"] in ("", *[n for n, _a in tables]):
            raise ValueError(f"module_graph: {what}: a table needs its own name, and values")
        tables.append((t["name"], _array(t["values"], f"{what}: table {t['name']!r}")))
    return p, tables


def _statistics(items, n_modules):
    out = []
    for s in items or []:
        if not isinstance(s, dict) or set(s) != {"name", "terms"} or not isinstance(s["name"], str) or not isinstance(s["terms"], list):
            raise ValueError(f"module_graph: statistics needs name and terms (lists of module indices); got {s!r}")
        for t in s["terms"]:
            if not isinstance(t, list) or not t or not all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < n_modules for i in t):
                raise ValueError(f"module_graph: statistics {s['name']!r}: a term is a non-empty list of module indices; got {t!r}")
        out.append((s["name"], [list(t) for t in s["terms"]]))
    return out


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
    for key in ("concurrent_modules", "async_execution", "report_virial", "report_atom_energies", "profiling"):
        if key in instance and not isinstance(instance[key], bool):
            raise ValueError(f"module_graph: {key} must be true or false; got {instance[key]!r}")
    d = instance.get("derivatives", [])
    if not isinstance(d, list) or not all(isinstance(n, str) and n for n in d):
        raise ValueError(f"module_graph: derivatives must be a list of Context parameter names; got {d!r}")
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
        if not isinstance(m.get("observe_only", False), bool):
            raise ValueError(f"module_graph: module {k}: observe_only must be true or false; got {m['observe_only']!r}")
        per_particle, tables = _data(m, k, n_atoms)
        out.append({"library": os.path.abspath(m["library"]), "config": cfg, "per_particle": per_particle, "tables": tables,
                    "weight": parse_weight(m.get("weight"), f"module_graph: module {k}"), "observe_only": m.get("observe_only", False),
                    "inputs": list(m.get("inputs") or []), "outputs": list(m.get("outputs") or []),
                    "produces_forces": bool(m.get("produces_forces", True)),
                    "globals": dict(m.get("globals") or {}), "neighbor_lists": lists})
    defaults = {}  # 同名参数是同一个 Context 参数:初值不一致时后写的会悄悄覆盖先写的
    for k, m in enumerate(out):
        for name, v in [*m["globals"].items(), *([m["weight"][1:]] if m["weight"][1] else [])]:
            if m["weight"][1] and defaults.get(name, float(v)) != float(v):
                raise ValueError(f"module_graph: parameter {name!r} has two defaults ({defaults[name]}, {v}) (module {k})")
            defaults[name] = float(v)
    return {"shared": shared, "modules": out, "statistics": _statistics(instance.get("statistics"), len(out))}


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
    for key, setter in (("report_virial", "setReportVirial"), ("report_atom_energies", "setReportAtomEnergies"),
                        ("profiling", "setProfiling")):
        if instance.get(key):
            if not hasattr(f, setter):
                raise ValueError(f"module_graph: {key} needs a MOLINKForce build of 2026-12-22 or later ({setter})")
            getattr(f, setter)(True)
    if instance.get("derivatives") and not hasattr(f, "addEnergyParameterDerivative"):
        raise ValueError("module_graph: derivatives needs a MOLINKForce build of 2026-12-23 b or later (addEnergyParameterDerivative)")
    for name in instance.get("derivatives", []):
        f.addEnergyParameterDerivative(name)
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
        if m["per_particle"]:
            for name in m["per_particle"][0]:
                f.addPerParticleParameter(name, k)
            for row in m["per_particle"][1].tolist():
                f.addParticle(row, k)
        for name, a in m["tables"]:
            f.setTableValues(f.addTable(name, list(a.shape), k), a.ravel().tolist(), k)
        for nl in m["neighbor_lists"]:
            li = f.addNeighborList(nl["name"], nl["a"], nl["b"], nl["d_max"], k)
            if nl["capacity"]:
                f.setNeighborListInitialCapacity(li, nl["capacity"], k)
        if kind is not None:
            checks.append((kind, m["library"], m["config"]["tag"]))
        if isinstance(m["config"].get("meta"), str):  # jax_mlp:模型目录里的厂商库要求(环境变量、库文件),只提示
            from molink.jaxmlp import vendor
            vendor.warn(os.path.dirname(os.path.abspath(m["config"]["meta"])))
    try:
        for name, dtype, count in g["shared"]:
            f.addSharedBuffer(name, dtype, count)
        for k, m in enumerate(g["modules"]):
            for b in m["outputs"]:
                f.addModuleOutput(b, k)
            for b in m["inputs"]:
                f.addModuleInput(b, k)
            f.setModuleProducesForces(k, m["produces_forces"])
        if g["statistics"] or any(m["observe_only"] or m["weight"] != (1.0, "", 1.0) for m in g["modules"]):
            if not hasattr(f, "setModuleWeight"):
                raise ValueError("weight, observe_only and statistics need a MOLINKForce build of 2026-12-22 r or later (setModuleWeight)")
            for k, m in enumerate(g["modules"]):
                w, name, default = m["weight"]
                f.setModuleWeight(k, w)
                f.setModuleWeightParameter(k, name, default)
                f.setModuleObserveOnly(k, m["observe_only"])
            for name, terms in g["statistics"]:
                i = f.addStatistics(name)
                for t in terms:
                    f.addStatisticsTerm(i, t)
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
