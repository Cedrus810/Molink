"""环境指纹(D-6;沿 HamiltonianIR scripts/env_fingerprint.py 做法移植并补 CUDA/GPU)。

确定性:不含时间戳;同一环境给出同一份 manifest。不算 hash(D-5)。
单独成文件,不进计划层报告(报告只引用它的文件名)。
"""
from __future__ import annotations

import platform
import re
import subprocess
from importlib import metadata
from pathlib import Path

_PACKAGES = ("numpy", "openmm", "pytest")


def _nvidia_smi():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        return [ln.strip() for ln in out.stdout.splitlines() if ln.strip()] or None
    except (OSError, subprocess.SubprocessError):
        return None


def _cuda_compiler(lib_dir):
    cache = Path(lib_dir) / "CMakeCache.txt"
    if not cache.exists():
        return None
    m = re.search(r"CMAKE_CUDA_COMPILER_VERSION:\w+=(\S+)", cache.read_text())
    if m:
        return m.group(1)
    m = re.search(r"CMAKE_CUDA_COMPILER:\w+=(\S+)", cache.read_text())
    return m.group(1) if m else None


def fingerprint(lib=None):
    pk = {}
    for name in _PACKAGES:
        try:
            pk[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pk[name] = None
    fp = {"python": platform.python_version(), "machine": platform.machine(),
          "packages": pk, "gpus": _nvidia_smi()}
    try:
        import openmm
        fp["openmm_git_revision"] = openmm.version.git_revision
    except ImportError:
        fp["openmm_git_revision"] = None
    if lib is not None:
        fp["kernelcraft_lib"] = {"arch": f"sm_{lib.arch}",
                                 "abi": lib.raw("kc_abi_version"),
                                 "cuda_compiler": _cuda_compiler(lib.path.parent)}
    return fp
