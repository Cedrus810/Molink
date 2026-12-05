"""POC 步 2:MOLINK 侧 observer 通道(父进程部分)。

行为逐条照 JAXPBSA online_async.AsyncPBSAReporter 搬(14 个行为测试对齐);
docs/JAXPBSA_CONNECTOR_ZCODE.md §3 的五处细节原样保留:
PYTHONPATH 保序、队列容量 max_pending+1(给 shutdown 留槽)、初始化失败不杀
子进程(强杀 CUDA/MPS 客户端可能连累同卡 OpenMM)、首帧尺寸检查用 worker
元数据里的 ref_extent、报告对齐 interval 网格(interval - step % interval)。

与 JAXPBSA_OBSERVER_DESIGN §2.3 的两处不同(本稿 §4,用户待裁决):
- CSV/JSONL 由父进程写(pump 线程收到即写、立即 flush,不等 poll;也不等
  用户回调),worker 不 import 任何落盘代码;
- manifest dtype 按实际通路 float64。

用法(设计稿 §2.7):
    with ObserverReporter("jaxpbsa_observer.yaml", instance={...}) as rep:
        simulation.reporters.append(rep)
        simulation.step(n)
"""

from __future__ import annotations

import atexit
import csv
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
import warnings
import weakref
from pathlib import Path

import numpy as np
from openmm import unit

from . import manifest_v02 as mc
from .channel import Wire

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]  # 仓库根:worker 子进程按 -m molink.observer.worker 导入

_LENGTH_UNITS = {"angstrom": unit.angstrom, "nm": unit.nanometer}

# 结果文件的列:模块字段前后的 runtime 列(契约 §3.3 标注规则)
_PRE_COLUMNS = ("step", "time_ps")
_POST_COLUMNS = ("collected_at_step", "analysis_s", "queue_wait_s", "latency_s", "flag")
_KNOWN_NONMODULE_KEYS = frozenset(
    _PRE_COLUMNS) | frozenset(_POST_COLUMNS) | {"type", "seq"}


# 框架特有的启动环境(契约 §3.6:与 MD 共卡时框架预分配必须关,这是 runtime 的仲裁职责,不靠 manifest 作者自觉;
# 原版 online_async.py:85 无条件设;验收 P4)。框架只出现在这里(契约 §3.7)。
_FRAMEWORK_ENV = {"jax": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def _worker_environment(env_before_start, cpu_threads,
                        mps_thread_percentage=None, mps_priority=None, framework=None):
    """组装 worker 环境(解释器启动前)。照搬 jaxpbsa.online_async 的三件事:
    环境变量不泄漏回父进程、线程数限制、MPS daemon 先查再设;外加框架特有的强制项。"""
    if isinstance(cpu_threads, bool) or int(cpu_threads) != cpu_threads or cpu_threads < 1:
        raise ValueError("cpu_threads must be a positive integer")
    if mps_thread_percentage is not None and (
            isinstance(mps_thread_percentage, bool)
            or int(mps_thread_percentage) != mps_thread_percentage
            or not 1 <= mps_thread_percentage <= 100):
        raise ValueError("mps_thread_percentage must be an integer in [1, 100]")
    if mps_priority is not None and mps_priority not in (0, 1):
        raise ValueError("mps_priority must be 0 (normal) or 1 (below normal)")
    env = os.environ.copy()
    env.update({k: str(v) for k, v in (env_before_start or {}).items()})
    env.update(_FRAMEWORK_ENV.get(framework, {}))  # 后设:manifest 不能把预分配再打开
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = str(int(cpu_threads))
    # 保留父进程 sys.path(去重),并保证本 POC 包可导入:scripts/ 遮蔽库的坑
    # jaxpbsa 踩过(online_async.py:88-93),worker 不许再踩一遍。
    # 父进程 sys.path 原序在前(含 sys.path[0]),本包根追加在后(验收 P13:初版插在最前,改变了原序)
    paths = [os.path.abspath(p or os.curdir) for p in sys.path] + [str(_PACKAGE_ROOT)]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(
        paths + env.get("PYTHONPATH", "").split(os.pathsep)))
    if mps_thread_percentage is not None or mps_priority is not None:
        control = shutil.which("nvidia-cuda-mps-control")
        if control is None:
            raise RuntimeError("MPS requested but nvidia-cuda-mps-control is unavailable")
        try:
            check = subprocess.run(
                [control], input="get_server_list\n", text=True, env=env,
                capture_output=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError("Cannot contact the MPS daemon") from exc
        if check.returncode:
            raise RuntimeError(
                "MPS requested but its daemon is unavailable. Start MPS before "
                "creating the OpenMM Context; use the same CUDA_MPS_PIPE_DIRECTORY.")
    if mps_thread_percentage is not None:
        env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(int(mps_thread_percentage))
    if mps_priority is not None:
        env["CUDA_MPS_CLIENT_PRIORITY"] = str(int(mps_priority))
    return env


# ---------------------------------------------------------------- 常驻 worker 池(startup.reuse: resident,契约 §3.9)
# 一个作业(本 Python 进程)里,环境完全相同的 reporter 依次复用同一个 worker 进程(环境变量只能在进程启动前设,
# 所以按整份环境逐项比较来匹配;不用 hash)。reporter 关闭时 worker 排空后回池,作业退出(atexit)或显式
# shutdown_resident_workers() 时逐个正常关停——不强杀(强杀 CUDA/MPS 客户端可能连累同卡 OpenMM)。
# 出过错的 worker 不回池;同时活着的多个 reporter 各用各的进程。
_POOL_LOCK = threading.Lock()
_POOL: list = []  # [(env_items, process, wire)] 空闲的常驻 worker


def _spawn(env):
    parent_sock, child_sock = socket.socketpair()
    wire = Wire(parent_sock)
    child_fd = child_sock.fileno()
    try:
        process = subprocess.Popen(
            [sys.executable, "-m", "molink.observer.worker", str(child_fd)],
            env=env, pass_fds=(child_fd,))
    except BaseException:
        wire.close()
        raise
    finally:
        child_sock.close()
    return process, wire


def _acquire(env, resident):
    """返回 (process, wire, from_pool)。resident 时优先取环境逐项相同、仍存活的空闲 worker。"""
    if resident:
        key = tuple(sorted(env.items()))
        with _POOL_LOCK:
            for i, (k, process, wire) in enumerate(_POOL):
                if k == key and process.poll() is None:
                    del _POOL[i]
                    return process, wire, True
    process, wire = _spawn(env)
    return process, wire, False


def _release_to_pool(env, process, wire):
    with _POOL_LOCK:
        _POOL.append((tuple(sorted(env.items())), process, wire))


def resident_workers():
    """当前空闲的常驻 worker 的 PID 列表(诊断 / 测试用)。"""
    with _POOL_LOCK:
        return [process.pid for _k, process, _w in _POOL]


def shutdown_resident_workers(timeout: float = 60.0):
    """正常关停池里所有空闲常驻 worker(发 shutdown、等 closed、等进程退出)。作业退出时 atexit 自动调用。"""
    with _POOL_LOCK:
        items = list(_POOL)
        _POOL.clear()
    for _k, process, wire in items:
        try:
            wire.send({"type": "shutdown"})
            if wire.poll(timeout):
                wire.recv()
        except (OSError, EOFError, RuntimeError):
            pass
        finally:
            wire.close()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            warnings.warn(f"resident observer worker {process.pid} did not exit within {timeout}s; "
                          "not killing it (CUDA/MPS client)", RuntimeWarning, stacklevel=2)


atexit.register(shutdown_resident_workers)


def _receive(wire, process):
    while not wire.poll(0.1):
        if process.poll() is not None:
            raise RuntimeError(
                f"observer worker exited with code {process.returncode}")
    header, _ = wire.recv()
    return header


class _RecordSink:
    """父进程侧结果落盘:每条立刻 flush(跑几小时崩了不能丢已算的帧)。"""

    def __init__(self, path, fields, fmt, meta):
        self.path, self.fields, self.fmt, self.meta = path, list(fields), fmt, meta
        self._fh = None
        self._csv = None
        self.n_rows = 0

    def _check_fields(self, rec):
        missing = [k for k in self.fields if k not in rec]
        extra = [k for k in rec if k not in self.fields
                 and k not in _KNOWN_NONMODULE_KEYS]
        if missing or extra:
            raise RuntimeError(
                f"结果字段与 manifest 不符 — 缺 {missing}, 多 {extra}")

    def write_record(self, rec):
        if self._fh is None:
            self._check_fields(rec)
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "w", buffering=1)
            if self.fmt == "csv":
                self._csv = csv.writer(self._fh)
                self._csv.writerow(list(_PRE_COLUMNS) + self.fields
                                   + list(_POST_COLUMNS))
            self._write_meta()
        if self.fmt == "csv":
            row = {**rec}
            row.setdefault("flag", None)
            self._csv.writerow([
                row.get(c, "") if row.get(c, "") is not None else ""
                for c in _PRE_COLUMNS] +
                [row.get(f, "") for f in self.fields] +
                [row.get(c, "") for c in _POST_COLUMNS])
        else:
            ordered = {k: rec.get(k) for k in _PRE_COLUMNS}
            ordered.update({f: rec.get(f) for f in self.fields})
            ordered.update({c: rec.get(c) for c in _POST_COLUMNS})
            self._fh.write(json.dumps(ordered) + "\n")
        self._fh.flush()
        self.n_rows += 1

    def _write_meta(self, final=None):
        meta = dict(self.meta)
        meta["columns"] = list(_PRE_COLUMNS) + self.fields + list(_POST_COLUMNS)
        if final:
            meta["final"] = final
        with open(str(self.path) + ".meta.json", "w") as handle:
            json.dump(meta, handle, indent=1, sort_keys=True)

    def close(self, final=None):
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        self._write_meta(final)


def _finalize_reporter(tasks, state):
    # 绝不在 finalizer 里等 GPU:独立 pump 持有 IPC,兜底请求排空后由它收尸。
    if not state["closing"]:
        tasks.put_nowait(None)  # 准入时预留了 shutdown 槽
        state["closing"] = True
    if state["pending"] > 0:
        warnings.warn(
            f"ObserverReporter discarded without close(): {state['pending']} "
            "pending frames; results may be lost. Use a context manager or close().",
            ResourceWarning, stacklevel=2)


class ObserverReporter:
    """OpenMM reporter:manifest + 实例配置驱动的 lagged observer。

    行为对齐 jaxpbsa.AsyncPBSAReporter 的语义:max_pending 含正在算的帧,
    积压默认报错(on_backlog='skip' 显式选、计数并首次告警);错误在下一次
    poll / report / close 抛出;结果文件每条 flush;close(timeout) 可重试、
    不杀正在初始化/计算的 CUDA/MPS 客户端;遗弃时 weakref.finalize 兜底。
    """

    def __init__(self, manifest, instance=None, *,
                 mps_thread_percentage=None, mps_priority=None,
                 close_timeout: float | None = 60.0, admission: dict | None = None):
        if os.name != "posix" or not hasattr(time, "CLOCK_MONOTONIC"):
            raise RuntimeError("ObserverReporter requires POSIX CLOCK_MONOTONIC")
        if close_timeout is not None and (
                not np.isfinite(close_timeout) or close_timeout < 0):
            raise ValueError("close_timeout must be finite and nonnegative, or None")
        m = mc.load_manifest(manifest)
        errs = mc.validate_manifest(m)
        if errs:
            raise ValueError("manifest 校验失败:\n  " + "\n  ".join(errs))
        inst = mc.load_instance(instance)
        errs = mc.validate_instance(m, inst)
        if errs:
            raise ValueError("instance 校验失败:\n  " + "\n  ".join(errs))

        timing = m.get("timing") or {}
        self.interval_steps = int(inst.get(
            "interval_steps", timing.get("interval_steps")))
        self.max_pending = int(inst.get(
            "max_pending", timing.get("max_pending", 2)))
        self.on_backlog = inst.get("on_backlog", timing.get("on_backlog", "error"))
        self.on_violation = inst.get("on_violation", "flag")
        self.close_timeout = close_timeout
        if int(self.interval_steps) != self.interval_steps or self.interval_steps <= 0:
            raise ValueError("interval_steps must be a positive integer")
        if int(self.max_pending) != self.max_pending or self.max_pending < 1:
            raise ValueError("max_pending must be a positive integer")

        atoms = inst.get("atoms")
        if atoms is None:
            self.solute_idx = None  # 全体系
        elif "indices" in atoms:
            self.solute_idx = np.asarray(atoms["indices"], dtype=int)
        else:
            self.solute_idx = np.load(atoms["indices_file"]).astype(int)
        if self.solute_idx is not None:
            if (self.solute_idx.size == 0
                    or (self.solute_idx < 0).any()
                    or np.unique(self.solute_idx).size != self.solute_idx.size):
                raise ValueError("atoms indices must be distinct nonnegative integers")

        process = m.get("process") or {}
        self.entry = process["entry"]
        snapshot = ((m.get("inputs") or {}).get("snapshot") or {})
        self._length_unit = _LENGTH_UNITS[(snapshot.get("units") or {}).get("length")]
        self.fields = list((((m.get("outputs") or {}).get("records")
                             or {}).get("fields") or {}).keys())
        self.sink_fmt = ((m.get("outputs") or {}).get("records") or {}).get("sink", "csv")
        out_path = (((inst.get("outputs") or {}).get("records") or {}).get("path"))

        gpu_mps = ((((m.get("resources") or {}).get("gpu") or {}).get("mps")) or {})
        mps_tp = (mps_thread_percentage if mps_thread_percentage is not None
                  else gpu_mps.get("thread_percentage"))
        mps_pr = (mps_priority if mps_priority is not None
                  else gpu_mps.get("priority"))

        self.run_id = uuid.uuid4().hex
        self.n_submitted = self.n_reports = self.n_skipped = self.n_flagged = 0
        self.total_analysis_s = self.total_submit_s = self.max_latency_s = 0.0
        self.latest_result = None
        self.ref_extent = None
        self.warmup_time_s = None
        self.worker_config = None
        self._failure = None
        self._closed = self._closing = False
        # 准入按 pending 计数;队列容量 max_pending+1,多的一个槽给 shutdown 哨兵
        self._tasks = queue.Queue(maxsize=self.max_pending + 1)
        self._results = queue.Queue()
        self._md_step = [0]  # pump 给 collected_at_step 用的父进程 MD 步数
        env = _worker_environment(process.get("env_before_start") or {},
                                  process.get("cpu_threads", 1),
                                  mps_tp, mps_pr,
                                  framework=(m.get("adapter") or {}).get("framework"))
        self.resident = (m.get("startup") or {}).get("reuse", "per_run") == "resident"
        self._env = env
        self._process, self._wire, self.worker_from_pool = _acquire(env, self.resident)
        self.worker_pid = self._process.pid
        self.worker_reused = False  # 分析器是否复用(entry + config 与上个会话相同)
        try:
            self._wire.send({"type": "init", "run_id": self.run_id,
                             "entry": self.entry,
                             "config": inst["module"]["config"],
                             "fields": self.fields,
                             "on_violation": self.on_violation})
            header = _receive(self._wire, self._process)
            if header.get("type") != "ready":
                raise RuntimeError(
                    "observer worker initialization failed:\n"
                    + str(header.get("message", header)))
            meta = header.get("metadata") or {}
            self.ref_extent = (float(meta["ref_extent"])
                               if meta.get("ref_extent") is not None else None)
            self.warmup_time_s = meta.get("warmup_time_s")
            self.worker_config = header.get("worker_config") or {}
            self.worker_reused = bool(header.get("reused"))
            self.worker_builds = header.get("builds")
        except BaseException:
            # 关 IPC 让初始化走完、worker 自然退出;强杀 CUDA/MPS 客户端可能
            # 连累同卡的 OpenMM(照搬 jaxpbsa.online_async:199-207)。
            self._wire.close()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            raise
        self._sink = _RecordSink(
            out_path, self.fields, self.sink_fmt,
            {"kind": "observer", "timing": {
                "policy": "lagged", "interval_steps": self.interval_steps,
                "max_pending": self.max_pending, "on_backlog": self.on_backlog},
             "on_violation": self.on_violation,
             "manifest": {"name": m.get("name"), "version": m.get("version")},
             # HamiltonianIR 准入核对结果(ADR-007;施工计划 H1-5):不给 = 未经准入,照跑但标明
             "admission": admission if admission is not None else {"status": "not_admitted"},
             "entry": self.entry, "run_id": self.run_id,
             "worker_config": self.worker_config, "sink": out_path,
             "startup": {"reuse": "resident" if self.resident else "per_run",
                         "worker_pid": self.worker_pid, "worker_from_pool": self.worker_from_pool,
                         "analyzer_reused": self.worker_reused}})
        self._finalizer_state = {"pending": 0, "closing": False}
        self._finalizer = weakref.finalize(
            self, _finalize_reporter, self._tasks, self._finalizer_state)
        # 绑定方法会永久保活 reporter,weakref.finalize 就看不见遗弃了;用静态方法
        self._released = threading.Event()  # 常驻:pump 正常 release 并把 worker 还回池后置位
        self._thread = threading.Thread(
            target=ObserverReporter._pump,
            args=(self._wire, self._process, self._tasks, self._results,
                  self._sink, self._md_step,
                  self._env if self.resident else None, self._released),
            name="molink-observer-ipc", daemon=True)
        self._thread.start()

    @staticmethod
    def _pump(wire, process, tasks, results, sink, md_step, resident_env=None, released=None):
        """resident_env 非 None(常驻):收到结束哨兵后发 release,worker 回池、进程不退出;否则发 shutdown。"""
        keep = False
        try:
            while True:
                task = tasks.get()
                if task is None:
                    if resident_env is not None:
                        wire.send({"type": "release"})
                        header = _receive(wire, process)
                        if header.get("type") != "released":
                            raise RuntimeError(
                                f"unexpected release response: {header.get('type')!r}")
                        keep = True
                        return
                    wire.send({"type": "shutdown"})
                    header = _receive(wire, process)
                    if header.get("type") != "closed":
                        raise RuntimeError(
                            f"unexpected shutdown response: {header.get('type')!r}")
                    return
                coords, seq, step, time_ps, submitted = task
                payload = np.ascontiguousarray(coords, dtype="<f8").tobytes()
                wire.send({"type": "frame", "seq": seq, "step": step,
                           "time_ps": time_ps, "submitted": submitted,
                           "shape": list(coords.shape), "dtype": "<f8"}, payload)
                header = _receive(wire, process)
                kind = header.get("type")
                if kind == "error":
                    raise RuntimeError(header.get("message", "worker error"))
                if kind != "record":
                    raise RuntimeError(f"unexpected worker response: {kind!r}")
                header["collected_at_step"] = md_step[0]
                sink.write_record(header)  # 父进程落盘:收到即写,不等用户 poll
                results.put(header)
        except Exception as exc:
            # EOFError 的 str() 为空;保留类型名给崩溃的子进程诊断
            results.put(RuntimeError(f"{type(exc).__name__}: {exc}"))
        finally:
            sink.close()
            if keep:  # 常驻且正常结束:worker 回池,不关 IPC、不等进程
                _release_to_pool(resident_env, process, wire)
                released.set()
            else:
                wire.close()
                process.wait()

    @property
    def pending(self):
        """已提交未收账的帧数;poll() 会刷新完成数。"""
        return self.n_submitted - self.n_reports

    def poll(self) -> list[dict]:
        """收走已完成的结果/错误,不等 GPU。"""
        completed = []
        while True:
            try:
                result = self._results.get_nowait()
            except queue.Empty:
                break
            if isinstance(result, Exception):
                self._failure = str(result)
            else:
                self.n_reports += 1
                self._finalizer_state["pending"] = self.pending
                if result.get("flag") is not None:
                    self.n_flagged += 1
                    if self.n_flagged == 1:  # 原版 online.py:483-487:flag 模式至少留一条可见痕迹(验收 P7)
                        print(f"[ObserverReporter] 首个被 flag 的帧 step {result['step']}: "
                              f"{result['flag']}", flush=True)
                self.total_analysis_s += result["analysis_s"]
                self.max_latency_s = max(self.max_latency_s, result["latency_s"])
                self.latest_result = result
                completed.append(result)
        if (not self._closing and not self._closed and not self._released.is_set()
                and self._process.poll() is not None):
            self._failure = self._failure or (
                f"worker exited with code {self._process.returncode}")
        if self._failure is not None:
            raise RuntimeError(f"observer background worker failed:\n{self._failure}")
        return completed

    def describeNextReport(self, simulation):
        self.poll()
        self._md_step[0] = int(simulation.currentStep)
        # 对齐 interval 网格:steps 是"距下次报告还差几步",不是固定间隔
        # (DCD@500 + 本 reporter@25000 的坑,jaxpbsa online.py:410-418)
        steps = self.interval_steps - simulation.currentStep % self.interval_steps
        return (steps, True, False, False, False, False)

    def report(self, simulation, state):
        start = time.perf_counter()
        self.poll()
        self._md_step[0] = int(simulation.currentStep)
        if self._closing or self._closed:
            raise RuntimeError("observer reporter is closing/closed")
        if self.pending >= self.max_pending:
            if self.on_backlog == "error":  # 契约词表 error|skip(jaxpbsa 原文是 raise)
                raise RuntimeError(
                    f"observer backlog: {self.pending} unfinished frames "
                    f"(max_pending={self.max_pending}); increase the sampling "
                    "interval or worker resources")
            self.n_skipped += 1
            if self.n_skipped == 1:
                warnings.warn(
                    "observer queue full: frame skipped; see n_skipped",
                    RuntimeWarning, stacklevel=2)
            return
        pos = state.getPositions(asNumpy=True).value_in_unit(self._length_unit)
        pos = np.asarray(pos, dtype=np.float64)
        coords = (pos[self.solute_idx] if self.solute_idx is not None else pos)
        # 序列化在 IPC 线程里做:现在就拿一份自有拷贝,MD 随即可以继续步进
        coords = np.array(coords, dtype=np.float64, copy=True)
        if coords.ndim != 2 or coords.shape[1] != 3 or not np.isfinite(coords).all():
            raise ValueError("invalid snapshot coordinates (shape or NaN/Inf)")
        # 单位哨兵只在首帧查(nm/Å 忘 ×10 是 10 倍误差,首帧必暴露;中途的
        # 尺度变化是 margin guard 该 flag 的物理事件,不能当单位错杀 MD)
        if self.n_submitted == 0 and self.ref_extent is not None:
            extent = float(np.linalg.norm(coords.max(0) - coords.min(0)))
            if not 1 / 3 < extent / self.ref_extent < 3:
                raise ValueError(
                    f"snapshot extent {extent:.1f} differs from reference "
                    f"{self.ref_extent:.1f}: check nm/Å and atoms indices")
        # POSIX CLOCK_MONOTONIC 在父子进程同纪元;队列时延不能拿无关的
        # per-process 性能计数器去减(照搬 jaxpbsa.online_async:319-323)
        task = (coords, self.n_submitted + 1, int(simulation.currentStep),
                float(state.getTime().value_in_unit(unit.picosecond)),
                time.clock_gettime(time.CLOCK_MONOTONIC))
        self._tasks.put_nowait(task)
        self.n_submitted += 1
        self._finalizer_state["pending"] = self.pending
        self.total_submit_s += time.perf_counter() - start

    def close(self, timeout: float | None = None):
        """排空已收下的帧并正常关停;出错后也可调用。超时后可重试。"""
        if self._closed:
            return
        if not self._closing:
            self._closing = True
            self._finalizer_state["closing"] = True
            self._tasks.put_nowait(None)  # 队列有一个备用槽:max_pending 含在算帧
        deadline = None if timeout is None else time.monotonic() + timeout
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise TimeoutError("observer is still draining; call close() again to finish")
        if not self._released.is_set():  # 常驻回池的 worker 不关 IPC、不等退出
            self._wire.close()
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                self._process.wait(timeout=remaining)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("observer worker is still exiting; retry close()") from exc
        self._closed = True
        self._finalizer.detach()
        self.poll()
        self._sink.close(final={
            "n_submitted": self.n_submitted, "n_reports": self.n_reports,
            "n_skipped": self.n_skipped, "n_flagged": self.n_flagged,
            "max_latency_s": self.max_latency_s})
        if self._process.returncode:
            raise RuntimeError(
                f"observer worker exited with code {self._process.returncode}")
        if self.pending:
            raise RuntimeError(
                f"observer closed with {self.pending} unaccounted frames")
        print(f"[ObserverReporter] submitted={self.n_submitted} "
              f"completed={self.n_reports} skipped={self.n_skipped} "
              f"flagged={self.n_flagged} max_latency={self.max_latency_s:.3f}s"
              + (f" resident_worker={self.worker_pid} analyzer_reused={self.worker_reused}"
                 if self.resident else ""),
              flush=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close(timeout=self.close_timeout)
