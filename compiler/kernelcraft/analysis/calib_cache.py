"""自动标定与缓存(M-D 第二段 D6,docs/PLAN_2026-11-22_MD2_FOUNDATION.md)。

首次使用时自动跑 cost.calibrate(kernel 常数)和 region_bench.calibrate_region(空力区域),结果连同机器身份存成
JSON;之后同一身份直接读。身份 = GPU 名、SM 数、计算能力、驱动版本、KERNELCRAFT ABI 版本,**逐字段比对**,
任何一项不同就重新标定,并在日志里写明哪一项不同(全局规则:不用 hash 判断缓存)。

缓存目录:参数 cache_dir,缺省环境变量 KERNELCRAFT_CALIB_DIR,再缺省 <仓库>/build/kernelcraft-calib。
文件名由身份字段拼成(可读;多台机器共用 NFS 时各写各的),读到后仍逐字段核对。
"""
from __future__ import annotations

import ctypes as C
import datetime as _dt
import json
import os
import re
from pathlib import Path

IDENTITY_FIELDS = ("gpu_name", "n_sm", "compute_capability", "driver_version", "kernelcraft_abi")
SCHEMA = 1


def _driver_version():
    """NVML 的驱动版本串(如 615.71.09);取不到时 None(此时身份里记 None,照样逐字段比)。"""
    try:
        nv = C.CDLL("libnvidia-ml.so.1")
        if nv.nvmlInit_v2() != 0:
            return None
        buf = C.create_string_buffer(96)
        rc = nv.nvmlSystemGetDriverVersion(buf, 96)
        nv.nvmlShutdown()
        return buf.value.decode() if rc == 0 else None
    except OSError:
        return None


def _gpu_name():
    """CUDA 设备 0(KERNELCRAFT 用的默认设备)的名字,经驱动 API;取不到时 None。"""
    try:
        cu = C.CDLL("libcuda.so.1")
        if cu.cuInit(0) != 0:
            return None
        dev = C.c_int()
        if cu.cuDeviceGet(C.byref(dev), 0) != 0:
            return None
        buf = C.create_string_buffer(256)
        return buf.value.decode() if cu.cuDeviceGetName(buf, 256, dev) == 0 else None
    except OSError:
        return None


def identity(lib):
    out, sm = (C.c_int * 4)(), (C.c_int * 1)()
    lib.call("kc_kernel_info", 0, out, sm)
    ma, mi = C.c_int(), C.c_int()
    lib.call("kc_device_cc", C.byref(ma), C.byref(mi))
    return {"gpu_name": _gpu_name(), "n_sm": int(sm[0]), "compute_capability": f"{ma.value}.{mi.value}",
            "driver_version": _driver_version(), "kernelcraft_abi": int(lib.raw("kc_abi_version"))}


def default_dir():
    env = os.environ.get("KERNELCRAFT_CALIB_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3] / "build" / "kernelcraft-calib"


def cache_path(ident, cache_dir=None):
    stem = "_".join(str(ident[k]) for k in IDENTITY_FIELDS)
    stem = re.sub(r"[^A-Za-z0-9._]+", "-", stem).strip("-")
    return Path(cache_dir or default_dir()) / f"{stem}.json"


def diff_identity(a, b):
    """逐字段比对,返回不同的字段 [(名字, 缓存里的值, 当前值)…]。"""
    return [(k, a.get(k), b.get(k)) for k in IDENTITY_FIELDS if a.get(k) != b.get(k)]


def _has_tsh_microbench(lib):
    """库有没有 microbench kind 10(2026-12-16 起编的库才有)。"""
    return _lib_can_bench(lib, "tsh")


def _lib_can_bench(lib, name):
    """库能不能标定 cost.KERNEL_IDS 里的这个 kernel:kc_kernel_info 认得它,且对应的 microbench kind 跑得起来。"""
    from . import cost
    out, sm, ms = (C.c_int * 4)(), (C.c_int * 1)(), C.c_double()
    kind, fit, _chk = cost._MB[name]
    try:
        lib.call("kc_kernel_info", cost.KERNEL_IDS[name], out, sm)
        lib.call("kc_microbench", kind, fit[0], 1, C.byref(ms))
        return True
    except Exception:  # noqa: BLE001
        return False


def missing_kernels(lib, consts):
    """2026-12-16(P2.4):库能标定、缓存里却没有的 kernel(通用化 12-16 P1.3 只查 tsh 的特判)。"""
    from . import cost
    have = set(consts.get("kernels", {}))
    return [nm for nm in cost._MB if nm not in have and _lib_can_bench(lib, nm)]


def _library(lib):
    """标定用的库文件 [大小, mtime](同一份库换目录不算变)。"""
    st = os.stat(lib.path)
    return [st.st_size, int(st.st_mtime)]


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_or_calibrate(lib, cache_dir=None, log=print, recalibrate=False):
    """返回 (consts, info):consts 可直接给 cost.Model / force_region.export(cost_consts=…)(含 "region");
    info = {"path", "action": "loaded" | "extended" | "calibrated", "reason", "seconds"?}。"""
    import time

    from ..runtime import cv_node_bench, region_bench
    from . import cost

    ident = identity(lib)
    path = cache_path(ident, cache_dir)
    reason = "调用方要求重新标定" if recalibrate else None
    if not recalibrate:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                data, reason = None, f"缓存读不了({type(e).__name__}: {e})"
            if data is not None:
                d = diff_identity(data.get("identity", {}), ident)
                if data.get("schema") != SCHEMA:
                    reason = f"缓存格式版本 {data.get('schema')} ≠ {SCHEMA}"
                elif d:
                    reason = "身份字段不同:" + "; ".join(f"{k}: 缓存 {x!r} → 当前 {y!r}" for k, x, y in d)
                elif missing_kernels(lib, data["consts"]):
                    reason = f"库能标定、缓存里没有的 kernel:{missing_kernels(lib, data['consts'])}(缓存写于新 kernel 加入之前)"
                elif int(lib.raw("kc_abi_version")) >= 16 and data["consts"].get("cv_nodes", {}).get("library") != _library(lib):
                    # 2026-12-22(D4):组 CV 节点的标定后来才加,且随 kernel 实现变(同一 ABI 版本重编也会变),所以比对库文件;
                    # 其余常数照旧,只补测这一段
                    why = "库文件变了" if "cv_nodes" in data["consts"] else "缺 cv_nodes"
                    log(f"[kernelcraft calib] 组 CV 节点的标定(cv_nodes)要补测:{why}")
                    t0 = time.perf_counter()
                    data["consts"]["cv_nodes"] = {**cv_node_bench.calibrate_cv_nodes(lib), "library": _library(lib)}
                    secs = time.perf_counter() - t0
                    data["cv_nodes_created"] = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
                    _write(path, data)
                    log(f"[kernelcraft calib] 补测 {secs:.1f} s,写入 {path}")
                    return data["consts"], {"path": str(path), "action": "extended", "reason": why, "seconds": secs}
                else:
                    log(f"[kernelcraft calib] 读缓存 {path}(身份逐字段一致)")
                    return data["consts"], {"path": str(path), "action": "loaded", "reason": None}
        else:
            reason = "没有这台机器的缓存"
    log(f"[kernelcraft calib] 重新标定:{reason}")
    t0 = time.perf_counter()
    consts = cost.calibrate(lib)
    consts["region"] = region_bench.calibrate_region(lib)
    if int(lib.raw("kc_abi_version")) >= 16:
        consts["cv_nodes"] = {**cv_node_bench.calibrate_cv_nodes(lib), "library": _library(lib)}
    secs = time.perf_counter() - t0
    _write(path, {"schema": SCHEMA, "identity": ident, "consts": consts,
                  "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"), "calibrate_seconds": secs})
    log(f"[kernelcraft calib] 标定 {secs:.1f} s,写入 {path}")
    return consts, {"path": str(path), "action": "calibrated", "reason": reason, "seconds": secs}
