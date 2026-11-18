"""sidecar 状态存储的紧凑单元测试(molink 补充;openmm-ES 侧由协议/续跑端到端测试覆盖,批次 C 移植)。

口径与 state_store.py 文档一致:work 目录日志 + 持久镜像、截断按行数并核对 tail 行、缺行填 {"missing": true}、
work 目录丢失时从镜像播种、incarnation 从 1 递增。
"""

import json
import os

import pytest

from molink.runtime.state_store import (JsonlLog, LogMirror, default_workdir, next_incarnation, remove_workdir,
                                        write_json_atomic)


def _rec(i: int) -> dict:
    return {"i": i, "v": i * 0.5}


def test_jsonl_log_append_truncate(tmp_path):
    log = JsonlLog(os.path.join(tmp_path, "a.jsonl"))
    for i in range(5):
        log.append(_rec(i))
    assert (log.lines, log.tail) == (5, json.dumps(_rec(4)))
    log.truncate(3)
    assert log.lines == 3 and json.loads(log.tail) == _rec(2)
    log.append(_rec(3))
    assert json.loads(open(log.path).readlines()[3]) == _rec(3)
    log.close()


def test_jsonl_log_truncate_checks_tail(tmp_path):
    path = os.path.join(tmp_path, "a.jsonl")
    log = JsonlLog(path)
    for i in range(5):
        log.append(_rec(i))
    log.close()
    # tail 行与 state 记录不符(别的运行留下的 work 目录)→ 丢弃后按 n 补 {"missing": true} 占位
    log = JsonlLog(path)
    log.truncate(3, tail=json.dumps(_rec(99)))
    assert log.lines == 3
    assert all(json.loads(l) == {"missing": True} for l in open(path).readlines())
    log.close()


def test_jsonl_log_missing_fill(tmp_path):
    path = os.path.join(tmp_path, "a.jsonl")
    log = JsonlLog(path)
    for i in range(5):
        log.append(_rec(i))
    log.close()
    open(path, "w").close()  # work 副本被清空、无镜像:行数按 state 记录补 missing 占位,行数保持一致
    log = JsonlLog(path)
    log.truncate(5, tail=json.dumps(_rec(4)))
    lines = open(path).readlines()
    assert len(lines) == 5 and all(json.loads(l) == {"missing": True} for l in lines)
    log.close()


def test_jsonl_log_seeded_from_durable(tmp_path):
    durable = os.path.join(tmp_path, "mirror", "a.jsonl")
    os.makedirs(os.path.dirname(durable))
    with open(durable, "w") as fh:
        fh.writelines(json.dumps(_rec(i)) + "\n" for i in range(4))
    work = os.path.join(tmp_path, "work", "a.jsonl")  # work 丢失(目录由调用方先建,worker 侧 os.makedirs)
    os.makedirs(os.path.dirname(work))
    log = JsonlLog(work, durable, warn=lambda m: None)
    assert (log.lines, log.tail) == (4, json.dumps(_rec(3)))
    log.close()


def test_log_mirror(tmp_path):
    work_dir, out_dir = tmp_path / "work", tmp_path / "out"
    work_dir.mkdir(); out_dir.mkdir()
    log = JsonlLog(str(work_dir / "a.jsonl"), str(out_dir / "a.jsonl"))
    log.append(_rec(1))
    mirror = LogMirror([log], every_s=60.0)
    assert mirror.once()
    assert json.loads((out_dir / "a.jsonl").read_text().splitlines()[0]) == _rec(1)
    log.append(_rec(2))
    assert mirror.once()  # 追量复制
    assert json.loads((out_dir / "a.jsonl").read_text().splitlines()[-1]) == _rec(2)
    log.close()


def test_incarnation_and_atomic_json(tmp_path):
    out = str(tmp_path)
    assert next_incarnation(out) == 1 and next_incarnation(out) == 2
    p = os.path.join(out, "s.json")
    write_json_atomic(p, {"step": 3})
    assert json.load(open(p)) == {"step": 3} and not os.path.exists(p + ".tmp")


def test_workdir_layout(tmp_path):
    out = str(tmp_path / "job")
    w = default_workdir(out, base=str(tmp_path / "shm"))
    user = os.environ.get("USER") or str(os.getuid())
    assert w == os.path.join(str(tmp_path / "shm"), f"om_es-{user}", os.path.abspath(out).lstrip("/"))
    remove_workdir(w)
    assert not os.path.exists(w)
