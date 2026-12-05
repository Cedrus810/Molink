"""构建期:cuEquivariance `uniform_1d` 的 plan 记录与 meta 字段(molink.jaxmlp.export --custom-call-lib cueq)。

docs/DESIGN_2026-12-03_CUEQ_ROUTE_B.md §5.2;由 experiments/2026-12-03_cueq_probe/b2_0_probe.py 转正。
CUDA lowering 时 cuequivariance_ops_jax 调 compile_uniform_1d_ctypes(...) 得到 int64 handle 写进 StableHLO。
本模块在 lower 期间换掉它:**先**按 argtypes 复制全部参数(原调用传的是临时 numpy 数组的指针,返回后可能已释放),
再调原函数,记下 handle。运行期(sdk/examples/jax_probe/cueq_loader.h)按记录顺序回放,核对 handle 相同。
只在导出进程里 import jax / cuequivariance;MD 进程不用本模块。
"""
from __future__ import annotations

import contextlib
import ctypes
import importlib.metadata
import os
import re
from pathlib import Path

TARGET = "uniform_1d_cuda"
SYMBOL = "execute_uniform_1d_cuda_handler"
PLANS_FILE = "cueq_plans.txt"
HEADER = "MOLINK_CUEQ_PLANS 1"
ARRAY_NAMES = (
    "batch_sizes", "buffer_batch_dim", "buffer_num_segments", "buffer_segments_dim", "index_configuration",
    "index_extent", "buffer_dtype", "operation_num_operands", "operation_buffers", "operation_num_paths",
    "operation_start_indices", "operation_start_coeffs", "path_indices", "path_coefficients",
)
_NARGS = 1 + 5 + 2 * len(ARRAY_NAMES) + 1  # name, 5 个标量, 14 组 (指针, 长度), 尾参


def _dist_file(dist: str, relative: str) -> str:
    path = str(Path(importlib.metadata.distribution(dist).locate_file(relative)).resolve())
    if not os.path.isfile(path):
        raise FileNotFoundError(f"cueq: {dist} has no {relative} ({path})")
    return path


def library_paths() -> tuple[list[str], str]:
    """(预载库, libcue_ops_jax.so),按装载顺序;都取导出环境里 pip 装的那一份的绝对路径。"""
    preload = [
        _dist_file("nvidia-cuda-nvrtc-cu12", "nvidia/cuda_nvrtc/lib/libnvrtc.so.12"),
        _dist_file("nvidia-cublas-cu12", "nvidia/cublas/lib/libcublasLt.so.12"),
        _dist_file("nvidia-cublas-cu12", "nvidia/cublas/lib/libcublas.so.12"),
        _dist_file("cuequivariance-ops-cu12", "cuequivariance_ops/lib/libcue_ops.so"),
    ]
    return preload, _dist_file("cuequivariance-ops-jax-cu12", "cuequivariance_ops_jax/lib/libcue_ops_jax.so")


def versions() -> dict:
    out = {}
    for dist in ("jax", "jaxlib", "cuequivariance", "cuequivariance-jax", "cuequivariance-ops-jax-cu12",
                 "cuequivariance-ops-cu12"):
        try:
            out[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            out[dist] = None
    return out


def _copy_i64(pointer, length: int) -> list[int]:
    if length == 0:
        return []
    if not pointer:
        raise ValueError("cueq: null array pointer with nonzero length")
    values = ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int64))
    return [int(values[i]) for i in range(length)]


@contextlib.contextmanager
def record():
    """with record() as plans: jax.jit(...).lower(...)  -> plans 按调用顺序列出每次 compile_uniform_1d_ctypes。"""
    from cuequivariance_ops_jax._uniform_1d import library
    original = library.compile_uniform_1d_ctypes
    plans: list[dict] = []

    def wrapped(*args):
        if len(args) != _NARGS:
            raise RuntimeError(f"cueq: compile_uniform_1d_ctypes got {len(args)} args, expected {_NARGS} "
                               "(cuequivariance_ops_jax changed; update molink/jaxmlp/cueq.py)")
        name = args[0].decode("utf-8") if isinstance(args[0], bytes) else str(args[0])
        if not name or any(c.isspace() for c in name):
            raise RuntimeError(f"cueq: plan name {name!r} must be non-empty without whitespace")
        plan = {"name": name, "scalars": [int(x) for x in args[1:6]], "arrays": {}, "tail": int(args[-1])}
        for k, array_name in enumerate(ARRAY_NAMES):
            plan["arrays"][array_name] = _copy_i64(args[6 + 2 * k], int(args[7 + 2 * k]))
        plan["handle_at_export"] = int(original(*args))
        plans.append(plan)
        return plan["handle_at_export"]

    library.compile_uniform_1d_ctypes = wrapped
    try:
        yield plans
    finally:
        library.compile_uniform_1d_ctypes = original


def write_plans(path: str, preload: list[str], ops_jax: str, plans: list[dict]) -> None:
    """cueq_loader.h 读的文本格式(见该文件头)。"""
    lines = [HEADER] + [f"PRELOAD {p}" for p in preload] + [f"OPS_JAX {ops_jax}"]
    for p in plans:
        lines.append(" ".join(map(str, ["PLAN", p["name"], *p["scalars"], p["tail"], p["handle_at_export"],
                                        len(ARRAY_NAMES)])))
        for array_name in ARRAY_NAMES:
            values = p["arrays"][array_name]
            lines.append(" ".join(map(str, ["ARRAY", array_name, len(values), *values])))
        lines.append("END_PLAN")
    Path(path).write_text("\n".join(lines) + "\n")


_CALL = re.compile(r"stablehlo\.custom_call @([A-Za-z0-9_.$-]+)")
_HANDLE = re.compile(r"\bhandle = (-?\d+) : i64")


def custom_calls(text: str) -> list[tuple[str, int | None]]:
    """StableHLO 文本里每个 custom_call 的 (目标名, handle 属性或 None)。"""
    out = []
    for line in text.splitlines():
        m = _CALL.search(line)
        if m:
            h = _HANDLE.search(line)
            out.append((m.group(1), int(h.group(1)) if h else None))
    return out
