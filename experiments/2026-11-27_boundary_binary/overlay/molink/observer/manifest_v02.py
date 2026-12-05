"""POC 步 1:v0.2 契约里 observer 这一种组合的独立校验器。

不动主线 molink/molink/manifest.py(它仍只认 v0.1/force_provider/same_step);
主线校验器认 v0.2 时,把这里的规则按 JAXPBSA_OBSERVER_DESIGN §2.3 的表合入。

本 POC 只支持契约 §3.3 组合表中 observer 行的一格:
    kind=observer + timing.policy=lagged + process.model=sidecar
    + adapter.type=python_callable
observer + segment_boundary + strict(同步 reporter)JAXPBSA 已有,不做。
"""

from __future__ import annotations

import json
import numbers
import re
from pathlib import Path

ENTRY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*$")


def load_manifest(manifest) -> dict:
    if isinstance(manifest, dict):
        return dict(manifest)
    if isinstance(manifest, (str, Path)):
        import yaml  # openmm_dev 里有;主线 schema 也走 yaml

        with open(manifest) as handle:
            return yaml.safe_load(handle)
    raise TypeError("manifest must be a dict or a path")


def load_instance(instance) -> dict:
    if instance is None:
        return {}
    if isinstance(instance, dict):
        return dict(instance)
    if isinstance(instance, (str, Path)):
        with open(instance) as handle:
            return json.load(handle)
    raise TypeError("instance must be a dict, a JSON path, or None")


def _err(res, where, msg):
    res.append(f"{where}: {msg}")


def _pos_int(v) -> bool:
    """正整数(不含 bool);非数字返回 False 而不是抛异常(验收 B3:初版 int("abc") 直接崩)。"""
    return isinstance(v, numbers.Integral) and not isinstance(v, bool) and v >= 1


def validate_manifest(m: dict) -> list[str]:
    """返回错误列表;空列表 = 通过。"""
    res: list[str] = []
    if m.get("abi_version") != "0.2":
        _err(res, "abi_version",
             f"observer 组合要求 '0.2',得到 {m.get('abi_version')!r}"
             "(v0.1 按 force_provider/same_step/in_process 解释,写不下 observer)")
    for key in ("name", "version"):
        if not isinstance(m.get(key), str) or not m[key]:
            _err(res, key, "必须是非空字符串")
    kind = m.get("kind")
    if kind != "observer":
        _err(res, "kind",
             f"本 POC 校验器只支持 observer,得到 {kind!r}(force_provider 走主线 v0.1)")
    timing = m.get("timing") or {}
    if not isinstance(timing, dict):
        _err(res, "timing", "必须是映射")
        timing = {}
    policy = timing.get("policy")
    if policy == "lagged":
        pass  # 本 POC 唯一支持的 policy
    elif policy == "segment_boundary":
        _err(res, "timing.policy",
             "observer + segment_boundary + strict(同步 reporter)本 POC 不做")
    else:
        _err(res, "timing.policy", f"{policy!r} 不在契约 §3.3 的 observer 行里")
    for key in ("interval_steps", "max_pending"):
        v = timing.get(key)
        if v is not None and not _pos_int(v):
            _err(res, f"timing.{key}", "若给出,必须是正整数(模块的默认值;实例可覆盖)")
    if timing.get("on_backlog") not in (None, "error", "skip"):
        _err(res, "timing.on_backlog", '若给出,必须是 "error" 或 "skip"')
    snapshot = (m.get("inputs") or {}).get("snapshot") or {}
    if not isinstance(snapshot, dict):
        _err(res, "inputs.snapshot", "必须是映射")
        snapshot = {}
    if snapshot.get("fields") != ["positions"]:
        _err(res, "inputs.snapshot.fields",
             f"本 POC 只接受 [positions],得到 {snapshot.get('fields')!r}")
    length = ((snapshot.get("units") or {}).get("length"))
    if length not in ("angstrom", "nm"):
        _err(res, "inputs.snapshot.units.length",
             f'必须是 "angstrom" 或 "nm",得到 {length!r}')
    if snapshot.get("dtype", "float64") != "float64":
        _err(res, "inputs.snapshot.dtype",
             f"本 POC 走 float64 通路,得到 {snapshot.get('dtype')!r}"
             "(JAX 数组精度由 worker 内 set_precision 另定,与线上 dtype 是两回事)")
    records = (m.get("outputs") or {}).get("records") or {}
    if not isinstance(records, dict):
        _err(res, "outputs.records", "必须是映射")
        records = {}
    fields = records.get("fields")
    if (not isinstance(fields, dict) or not fields
            or not all(isinstance(k, str) and isinstance(v, (str, int))
                       for k, v in fields.items())):
        _err(res, "outputs.records.fields",
             "必须是非空映射 {字段名: 单位};返回 dict 的键必须与之对得上")
    if records.get("sink") not in ("csv", "jsonl"):
        _err(res, "outputs.records.sink", '必须是 "csv" 或 "jsonl"')
    process = m.get("process") or {}
    if not isinstance(process, dict):
        _err(res, "process", "必须是映射")
        process = {}
    if process.get("model") != "sidecar":
        _err(res, "process.model", "observer 通路要求 sidecar(本 POC)")
    entry = process.get("entry")
    if not isinstance(entry, str) or not ENTRY_RE.match(entry):
        _err(res, "process.entry", f'必须是 "module:func",得到 {entry!r}')
    env_before = process.get("env_before_start", {})
    if (not isinstance(env_before, dict)
            or not all(isinstance(k, str) and isinstance(v, (str, int))
                       for k, v in env_before.items())):
        _err(res, "process.env_before_start",
             "若给出,必须是 {环境变量: 值} 的字符串映射(在解释器启动前设置)")
    cpu_threads = process.get("cpu_threads", 1)
    if not _pos_int(cpu_threads):
        _err(res, "process.cpu_threads", "若给出,必须是正整数")
    gpu = (m.get("resources") or {}).get("gpu") or {}
    if gpu.get("critical_path"):
        _err(res, "resources.gpu.critical_path",
             "observer 不在关键路径上,必须为 false(契约 §3.6)")
    memory = gpu.get("memory") or {}
    if memory.get("framework_prealloc"):
        _err(res, "resources.gpu.memory.framework_prealloc",
             "与 MD 共卡时框架预分配必须关掉(JAX 默认预占 75% 显存,契约 §3.6)")
    mps = gpu.get("mps") or {}
    if mps:
        tp = mps.get("thread_percentage")
        if tp is not None and not (_pos_int(tp) and tp <= 100):
            _err(res, "resources.gpu.mps.thread_percentage",
                 "若给出,必须是 [1, 100] 内整数")
        if mps.get("priority") not in (None, 0, 1):
            _err(res, "resources.gpu.mps.priority", "若给出,必须是 0 或 1")
    adapter = m.get("adapter") or {}
    if (adapter.get("type")) != "python_callable":
        _err(res, "adapter.type",
             f"本 POC 只支持 python_callable,得到 {adapter.get('type')!r}")
    if not isinstance(adapter.get("framework"), str):
        _err(res, "adapter.framework", "必须是字符串(none/jax/torch…)")
    lifecycle = m.get("lifecycle") or {}
    if lifecycle.get("checkpoint", "none") != "none":
        _err(res, "lifecycle.checkpoint",
             "observer 本 POC 只做 none(契约 §4.1;joint 是 periodic_update 的事)")
    if lifecycle.get("resume", "fresh") != "fresh":
        _err(res, "lifecycle.resume", "observer 本 POC 只做 fresh")
    if (m.get("startup") or {}).get("reuse", "per_run") not in ("per_run", "resident"):
        _err(res, "startup.reuse", '若给出,必须是 "per_run" 或 "resident"')
    return res


def validate_instance(manifest: dict, inst: dict) -> list[str]:
    """实例配置(一次 MD 作业)的校验;manifest 只出默认值,实例可覆盖 timing。"""
    res: list[str] = []
    timing = manifest.get("timing") or {}
    for key, source in (("interval_steps", timing.get("interval_steps")),
                        ("max_pending", timing.get("max_pending")),
                        ("on_backlog", timing.get("on_backlog"))):
        if key in inst and inst[key] is not None:
            continue  # 实例覆盖,下面统一检查值
        if source is None and key == "interval_steps":
            _err(res, "interval_steps", "manifest 与实例都没给,必须给一个")
    v = inst.get("interval_steps", timing.get("interval_steps"))
    if not _pos_int(v):
        _err(res, "interval_steps", "必须是正整数")
    for key in ("max_pending",):
        v = inst.get(key, timing.get(key))
        if v is not None and not _pos_int(v):
            _err(res, key, "若给出,必须是正整数")
    v = inst.get("on_backlog", timing.get("on_backlog", "error"))
    if v not in ("error", "skip"):
        _err(res, "on_backlog", '必须是 "error" 或 "skip"')
    v = inst.get("on_violation", "flag")
    if v not in ("flag", "raise"):
        _err(res, "on_violation", '必须是 "flag" 或 "raise"')
    atoms = inst.get("atoms")
    if atoms is not None:
        if not isinstance(atoms, dict):
            _err(res, "atoms", "必须是映射;缺省 = 全体系")
        elif "indices" in atoms:
            idx = atoms["indices"]
            if (not isinstance(idx, list) or not idx
                    or not all(isinstance(i, int) and i >= 0 for i in idx)
                    or len(set(idx)) != len(idx)):
                _err(res, "atoms.indices", "必须是非负、互不重复的整数列表")
        elif "indices_file" in atoms:
            if not isinstance(atoms["indices_file"], str):
                _err(res, "atoms.indices_file", "必须是 .npy 路径")
        else:
            _err(res, "atoms", "只认 indices / indices_file;缺省 = 全体系")
    sink = ((manifest.get("outputs") or {}).get("records") or {}).get("sink", "csv")
    path = ((inst.get("outputs") or {}).get("records") or {}).get("path")
    if not isinstance(path, (str, Path)):  # csv / jsonl 都由父进程写文件(验收 B4:初版只查 csv)
        _err(res, "outputs.records.path", f"{sink} sink 必须给输出路径")
    module = inst.get("module")
    if not isinstance(module, dict) or "config" not in module:
        _err(res, "module.config", "必须给(传给入口 build 的纯 JSON 配置)")
    else:
        try:
            json.dumps(module["config"])
        except (TypeError, ValueError) as exc:
            _err(res, "module.config", f"必须是纯 JSON(契约 §2 不传 pickle): {exc}")
    return res
