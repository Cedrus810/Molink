"""恢复点文件的大小 / sha256 核对(2026-12-16,docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md 底座 TODO P0.2)。

SegmentRunner 写 checkpoint 时把它指名的 .chk(与 tables_<step>.npz)的大小和 sha256 记进 state.json["files"],续跑与
resume_from 先核对再加载。覆盖:截断(2026-12-07 实测 Reference 的 .chk 截掉后部仍能加载、步数照对,当时查不出)、
同一步文件换成另一次运行的同名文件、写入中断(残留 .tmp)。旧格式(无 "files")照旧只查存在与可加载。
夹具同 test_resume_from.py(8 粒子 Reference 链,确定性;checkpoint 每 100 步)。
"""
import json
import os
import shutil

import pytest

from helpers import build_context
from test_resume_from import FIRST, TOTAL, _runner, _snapshot, _steps


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("resume_files")
    base, ref = str(root / "base"), str(root / "ref")
    r, _ = _runner(base)
    r.run(FIRST)
    r, _ = _runner(ref)
    r.run(TOTAL)
    other = str(root / "other")   # 同一步、不同轨迹:初速度不同
    r, ctx = _runner(other)
    import openmm.unit as u
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 99)
    r.run(FIRST)
    return base, ref, other


def _copy(src, tmp_path, name):
    d = str(tmp_path / name)
    shutil.copytree(src, d)
    return d


def test_state_records_files(runs):
    base, _, _ = runs
    st = json.load(open(os.path.join(base, "state.json")))
    rec = st["files"]["checkpoint"]
    assert rec["size"] == os.path.getsize(os.path.join(base, "checkpoint_200.chk")) and len(rec["sha256"]) == 64
    assert json.load(open(os.path.join(base, "state_100.json")))["files"]["checkpoint"]["size"] > 0


@pytest.mark.parametrize("damage", ["truncate_tail", "swap_same_step"])
def test_damaged_checkpoint_refused_and_untouched(runs, tmp_path, damage):
    base, _, other = runs
    d = _copy(base, tmp_path, damage)
    p = os.path.join(d, "checkpoint_200.chk")
    if damage == "truncate_tail":
        data = open(p, "rb").read()
        open(p, "wb").write(data[:len(data) // 3])
    else:
        shutil.copy(os.path.join(other, "checkpoint_200.chk"), p)
    before = _snapshot(d)
    r, _ = _runner(d)
    with pytest.raises(ValueError, match="truncated|sha256"):
        r.run(TOTAL)
    assert _snapshot(d) == before


def test_resume_from_older_truncated_refused(runs, tmp_path):
    base, _, _ = runs
    d = _copy(base, tmp_path, "older")
    p = os.path.join(d, "checkpoint_100.chk")
    data = open(p, "rb").read()
    open(p, "wb").write(data[:len(data) // 3])
    before = _snapshot(d)
    r, _ = _runner(d, resume_from=100)
    with pytest.raises(RuntimeError, match="nothing was changed"):
        r.run(TOTAL)
    assert _snapshot(d) == before


def test_interrupted_write_leftovers_resume_like_continuous(runs, tmp_path):
    """写到一半中断:残留 checkpoint_300.chk.tmp / state.json.tmp,state.json 仍指第 200 步 → 照常续跑,与连续作业一致。"""
    base, ref, _ = runs
    d = _copy(base, tmp_path, "interrupted")
    open(os.path.join(d, "checkpoint_300.chk.tmp"), "wb").write(b"half")
    open(os.path.join(d, "state.json.tmp"), "w").write('{"step": 300, "chec')
    r, _ = _runner(d)
    r.run(TOTAL)
    assert _steps(d) == _steps(ref)
    assert open(os.path.join(d, "colvar.dat")).read() == open(os.path.join(ref, "colvar.dat")).read()


def test_legacy_state_without_files_resumes(runs, tmp_path):
    base, ref, _ = runs
    d = _copy(base, tmp_path, "legacy")
    sp = os.path.join(d, "state.json")
    st = json.load(open(sp))
    st.pop("files")
    json.dump(st, open(sp, "w"))
    r, _ = _runner(d)
    r.run(TOTAL)
    assert open(os.path.join(d, "colvar.dat")).read() == open(os.path.join(ref, "colvar.dat")).read()
