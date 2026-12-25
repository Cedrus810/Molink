"""显存:查空闲、启动前检查、记实测(2026-12-22,F5;docs/DESIGN_2026-12-18_SUBSTRATE_SYSTEM_PATCH_AND_ENSEMBLE_RUNTIME.md §3.3)。

gpu_memory 配置(molink.compose 的 execution.gpu_memory;都由用户给,没有缺省阈值):
  expected_mb   一个副本预计用多少(上一次运行的 run.json 里 gpu_memory.process_mb 是实测值)
  replicas      同卡要跑几个副本(缺省 1)
  min_free_mb   另外要留多少(缺省 0)
  on_shortage   "warn"(缺省)| "refuse"
PJRT(jax_mlp 模块)建客户端时已固定不预占显存(sdk/examples/jax_probe/pjrt_util.h),所以这里没有它的比例设置;KERNELCRAFT 的中间
缓冲由 kernelcraft_region 的 memory: arena 打包。
"""
from __future__ import annotations

import ctypes
import os

_KEYS = {"expected_mb", "replicas", "min_free_mb", "on_shortage"}


class _Mem(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _Proc(ctypes.Structure):   # nvmlProcessInfo_t(v2 / v3)
    _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong), ("gi", ctypes.c_uint), ("ci", ctypes.c_uint)]


def device_memory(device: int = 0) -> dict | None:
    """CUDA 设备 device(按本进程看到的编号)的 {"total_mb", "free_mb", "process_mb"};没有 GPU / NVML 时 None。process_mb:本进程
    用的(驱动不给时 None)。"""
    try:
        cu, nv = ctypes.CDLL("libcuda.so.1"), ctypes.CDLL("libnvidia-ml.so.1")
    except OSError:
        return None
    dev, bus = ctypes.c_int(), ctypes.create_string_buffer(32)
    if cu.cuInit(0) or cu.cuDeviceGet(ctypes.byref(dev), int(device)) or cu.cuDeviceGetPCIBusId(bus, 32, dev) or nv.nvmlInit_v2():
        return None
    try:
        h, m = ctypes.c_void_p(), _Mem()
        if nv.nvmlDeviceGetHandleByPciBusId_v2(bus, ctypes.byref(h)) or nv.nvmlDeviceGetMemoryInfo(h, ctypes.byref(m)):
            return None
        out = {"total_mb": m.total / 2**20, "free_mb": m.free / 2**20, "process_mb": None}
        fn = getattr(nv, "nvmlDeviceGetComputeRunningProcesses_v3", None)
        n, arr = ctypes.c_uint(256), (_Proc * 256)()
        if fn is not None and fn(h, ctypes.byref(n), arr) == 0:
            for p in arr[:n.value]:
                if p.pid == os.getpid() and p.used != 2**64 - 1:
                    out["process_mb"] = p.used / 2**20
        return out
    finally:
        nv.nvmlShutdown()


def parse(cfg) -> dict:
    """核对 gpu_memory 配置。"""
    if not isinstance(cfg, dict) or set(cfg) - _KEYS:
        raise ValueError(f"gpu_memory must be a mapping with keys from {sorted(_KEYS)}; got {cfg!r}")
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0  # noqa: E731
    for k in ("expected_mb", "min_free_mb"):
        if k in cfg and not num(cfg[k]):
            raise ValueError(f"gpu_memory.{k} must be a number >= 0; got {cfg[k]!r}")
    r = cfg.get("replicas", 1)
    if not isinstance(r, int) or isinstance(r, bool) or r < 1:
        raise ValueError(f"gpu_memory.replicas must be an integer >= 1; got {r!r}")
    if cfg.get("on_shortage", "warn") not in ("warn", "refuse"):
        raise ValueError(f"gpu_memory.on_shortage must be warn or refuse; got {cfg['on_shortage']!r}")
    return {"expected_mb": 0, "replicas": 1, "min_free_mb": 0, "on_shortage": "warn", **cfg}


def check(cfg: dict, device: int = 0, memory: dict | None = None) -> dict:
    """返回 {"need_mb", "free_mb", "ok", "message"};不够而且 on_shortage = refuse 时抛 MemoryError。查不到显存时 ok = None。"""
    c = parse(cfg)
    m = memory if memory is not None else device_memory(device)
    need = c["replicas"] * c["expected_mb"] + c["min_free_mb"]
    if m is None:
        return {"need_mb": need, "free_mb": None, "ok": None, "message": "GPU memory could not be read; not checked"}
    ok = m["free_mb"] >= need
    msg = (f"GPU memory: {m['free_mb']:.0f} MB free of {m['total_mb']:.0f}, needed {need:.0f} "
           f"({c['replicas']} x {c['expected_mb']:.0f} + {c['min_free_mb']:.0f} kept free)")
    if not ok:
        msg += ": not enough; run fewer replicas on this card, wait for the other jobs, or use another card"
        if c["on_shortage"] == "refuse":
            raise MemoryError(msg)
    return {"need_mb": need, "free_mb": m["free_mb"], "ok": ok, "message": msg}
