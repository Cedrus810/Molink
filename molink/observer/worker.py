"""POC 步 2:worker 子进程入口。环境在解释器启动前由父进程设好。

除本 POC 包(worker 本身)外不 import 任何 MOLINK 代码;分析器按
"module:func" 导入(POC:molink.observer.entries.fake / molink.observer.entries.jaxpbsa;
正式版:jaxpbsa.molink_entry:build)。

入口契约(JAXPBSA_OBSERVER_DESIGN §2.4):
    build(config) -> analyze(coords[length_unit 单位, float64]) -> dict
    返回 dict 只放标量;字段名与 manifest outputs.records.fields 对得上,
    多出/缺少由本 worker 在第一帧报错。违规由模块判定,放进 "flag" 字段
    (None = 无问题);on_violation 策略由本 worker 执行(raise:报错回传)。
"""

from __future__ import annotations

import importlib
import json
import os
import socket
import sys
import time
import traceback

import numpy as np

from .channel import Wire

_SCALARS = (bool, int, float, str, type(None))

_WORKER_ENV_KEYS = (
    "CUDA_VISIBLE_DEVICES", "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
    "CUDA_MPS_CLIENT_PRIORITY", "XLA_PYTHON_CLIENT_PREALLOCATE",
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _import_entry(spec: str):
    module, _, attr = spec.partition(":")
    return getattr(importlib.import_module(module), attr)


def _check_fields(out: dict, fields: list[str], where: str) -> None:
    missing = [k for k in fields if k not in out]
    extra = [k for k in out if k not in fields and k != "flag"]
    if missing or extra:
        raise RuntimeError(
            f"{where}: 模块返回的字段与 manifest 不符 — 缺 {missing}, 多 {extra}")
    bad = {k: type(v).__name__ for k, v in out.items()
           if k != "flag" and not isinstance(v, _SCALARS)}
    if bad:
        raise RuntimeError(
            f"{where}: 模块返回了非标量字段 {bad}(solver_iters 这类要在入口拆成"
            " iter_c/iter_r/iter_l)")


def _build(entry: str, config: dict):
    build = _import_entry(entry)
    built = build(config)
    analyze = getattr(built, "analyze", None)
    if not callable(analyze):
        if callable(built):
            analyze = built  # 入口可以直接返回闭包
        else:
            raise RuntimeError("entry 必须返回 callable 或带 .analyze 的对象")
    # 元数据:closure/对象上的属性(可选);ref_extent 供父进程首帧单位哨兵
    meta = dict(getattr(analyze, "metadata", None) or {})
    for attr in ("ref_extent", "warmup_time_s", "margin_flag"):
        v = getattr(analyze, attr, None)
        if v is not None and attr not in meta:
            meta[attr] = v
    meta = {k: (v if isinstance(v, _SCALARS) else str(v)) for k, v in meta.items()}
    return analyze, meta


def _session(wire, analyze, fields, on_violation) -> str:
    """一个 reporter 会话:处理帧,直到 release(常驻:回池)或 shutdown(退出)。返回收到的结束消息类型。"""
    checked = False
    while True:
        h, payload = wire.recv()
        kind = h.get("type")
        if kind == "release":
            wire.send({"type": "released"})
            return "release"
        if kind == "shutdown":
            wire.send({"type": "closed"})
            return "shutdown"
        if kind != "frame":
            raise RuntimeError(f"unexpected message {kind!r}")
        # 拷成可写数组:原版经 pickle 收到的是可写数组,分析器可能原地改输入(验收 B5)
        coords = np.frombuffer(payload, dtype=h["dtype"]).reshape(h["shape"]).copy()
        # 共享 POSIX 单调时钟:父进程的提交时刻也是 CLOCK_MONOTONIC
        start = time.clock_gettime(time.CLOCK_MONOTONIC)
        out = analyze(coords)
        analysis_s = time.clock_gettime(time.CLOCK_MONOTONIC) - start
        if not checked:
            _check_fields(out, fields, f"第一帧 (step {h['step']})")
            checked = True
        flag = out.get("flag")
        if on_violation == "raise" and flag:
            raise RuntimeError(f"[step {h['step']}] {flag}")
        rec = {"type": "record", "seq": h["seq"], "step": h["step"], "time_ps": h["time_ps"]}
        rec.update({k: out[k] for k in fields})
        rec.update({
            "flag": flag,
            "analysis_s": analysis_s,
            "queue_wait_s": start - h["submitted"],
            "latency_s": time.clock_gettime(time.CLOCK_MONOTONIC) - h["submitted"],
        })
        wire.send(rec)


def run(fd: int) -> None:
    """一个 worker 进程可以接多个会话(startup.reuse: resident,契约 §3.9):每个 reporter 发一次 init,
    结束时发 release(回池,进程留着)或 shutdown(退出)。init 的 entry 与 config(按 JSON 内容逐字比较,
    不用 hash)和上一个会话相同时直接复用已建好的分析器(省掉构建与 JAX 编译);不同就在本进程里重建。
    per_run 模式下父进程只发一次 init,结束发 shutdown,行为与原来相同。"""
    wire = Wire(socket.socket(fileno=int(fd)))
    cached = {"entry": None, "config_json": None, "analyze": None, "meta": None, "builds": 0}
    try:
        while True:
            header, _ = wire.recv()
            kind = header.get("type")
            if kind == "shutdown":
                wire.send({"type": "closed"})
                return
            if kind != "init":
                raise RuntimeError(f"expected init, got {kind!r}")
            config_json = json.dumps(header["config"], sort_keys=True)
            reused = (cached["analyze"] is not None and cached["entry"] == header["entry"]
                      and cached["config_json"] == config_json)
            if not reused:
                cached["analyze"] = cached["meta"] = None  # 先丢旧分析器,构建失败时不留半新半旧
                analyze, meta = _build(header["entry"], header["config"])
                cached.update(entry=header["entry"], config_json=config_json, analyze=analyze,
                              meta=meta, builds=cached["builds"] + 1)
            wire.send({"type": "ready", "metadata": cached["meta"],
                       "worker_config": {k: os.environ.get(k) for k in _WORKER_ENV_KEYS},
                       "reused": reused, "builds": cached["builds"], "pid": os.getpid()})
            end = _session(wire, cached["analyze"], list(header["fields"]),
                           header.get("on_violation", "flag"))
            if end == "shutdown":
                return
    except (EOFError, BrokenPipeError):
        # 父进程在初始化/取消时关掉了 IPC:已提交的帧在分析器内部同步完后正常退出。
        pass
    except Exception:
        try:
            wire.send({"type": "error", "message": traceback.format_exc()})
        except OSError:
            pass
    finally:
        wire.close()


if __name__ == "__main__":
    run(int(sys.argv[1]))
