"""恢复点文件的写入与核对（2026-12-16；docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md 底座 TODO P0.1 / P0.2）。

`molink run` 的 force_provider 路径和 SegmentRunner（含 SidecarRunner）共用：
  write_atomic(path, data) -> {"size", "sha256"}：先写 path.tmp 再改名，返回的记录写进 state.json["files"][<角色>]；
  verify(path, rec, what) -> bytes：读文件；rec 不为空时核对大小与 sha256，不符抛 ResumeFileError。
state.json 由最后写入，它记的 size / sha256 对应它指名的文件，所以能查出截断、同一步文件被另一次运行的同名文件替换、
以及写到一半的文件。2026-12-16 之前写的 state.json 没有 "files"：只能查文件存在和可加载（截断的 OpenMM checkpoint
在 Reference 平台上实测能加载、步号也对，这类旧输出查不出截断）。
"""
from __future__ import annotations

import hashlib
import os


class ResumeFileError(ValueError):
    pass


def write_atomic(path: str, data: bytes) -> dict:
    with open(path + ".tmp", "wb") as fh:
        fh.write(data)
    os.replace(path + ".tmp", path)
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def verify(path: str, rec: dict | None, what: str) -> bytes:
    if not os.path.isfile(path):
        raise ResumeFileError(f"{os.path.basename(path)} ({what}) is missing")
    data = open(path, "rb").read()
    if rec:
        if len(data) != int(rec.get("size", -1)):
            raise ResumeFileError(f"{os.path.basename(path)} has {len(data)} bytes, state.json recorded "
                                  f"{rec.get('size')} ({what} truncated or replaced)")
        if hashlib.sha256(data).hexdigest() != rec.get("sha256"):
            raise ResumeFileError(f"{os.path.basename(path)} does not match the sha256 recorded in state.json "
                                  f"({what} changed or swapped with another file)")
    return data
