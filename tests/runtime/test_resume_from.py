"""resume_from 回退(2026-12-07,docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md §1、docs/HANDOFF_2026-11-30.md):
先校验较旧恢复点(身份、CV 列、.chk 能读回且步数对、Sidecar 的 tables_<step>.npz 能读出),通过后才发布 state.json、
清理较新快照、截断输出。校验失败时 state.json、较新快照与输出原样,之后仍能从较新恢复点续跑。

夹具:tests/runtime/helpers.py 的 8 粒子 Reference 链(确定性)。checkpoint 每 100 步(N = 50,checkpoint_every = 2),
keep_checkpoints = 3,先跑到 200 步。Sidecar 部分不起 Sidecar 进程:给真实 checkpoint 的 state 文件补 sidecar 块与
tables_<step>.npz,_resume 换成只记录(本文件只测 _start 的校验与切换)。
"""
import json
import os
import shutil

import numpy as np
import pytest

from helpers import DictIdentity, DistReadout, ParamTarget, RampSchedule, build_context
from molink.runtime.segment import SegmentRunner, tables_file
from molink.runtime.sidecar_runner import SidecarRunner

N, FIRST, TOTAL = 50, 200, 300
BIAS = {"name": "us", "kind": "harmonic", "cvs": ["d"], "kappa": [200.0],
        "update_schedule": [{"step": 0, "at": [-1.2]}, {"step": TOTAL, "at": [1.0]}]}


def _runner(outdir, cls=SegmentRunner, **kw):
    _, ctx = build_context(at0=-1.2)
    r = cls.__new__(cls) if cls is not SegmentRunner else None
    args = (ctx, ParamTarget(), DistReadout(), DictIdentity(BIAS), N, outdir)
    opts = dict(run_id="resume-from-test", checkpoint_every=2, keep_checkpoints=3, local_schedule=RampSchedule(BIAS),
                async_checkpoint=False, log=lambda m: None, **kw)
    if r is None:
        return SegmentRunner(*args, **opts), ctx
    SegmentRunner.__init__(r, *args, **opts)  # Sidecar 部分:不连 Sidecar,只用 SegmentRunner 的状态
    return r, ctx


def _final(ctx):
    st = ctx.getState(getPositions=True, getVelocities=True)
    return st.getPositions(asNumpy=True)._value, st.getVelocities(asNumpy=True)._value


def _snapshot(d):
    return {f: open(os.path.join(d, f), "rb").read() for f in sorted(os.listdir(d))}


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("resume_from") / "base")
    r, _ = _runner(d)
    r.run(FIRST)
    files = sorted(os.listdir(d))
    assert {"checkpoint_100.chk", "checkpoint_200.chk", "state_100.json", "state_200.json", "state.json"} <= set(files)
    assert json.load(open(os.path.join(d, "state.json")))["step"] == FIRST
    return d


def _copy(base, tmp_path, name="run"):
    d = str(tmp_path / name)
    shutil.copytree(base, d)
    return d


def _steps(d):
    return [int(l.split()[0]) for l in open(os.path.join(d, "colvar.dat")) if not l.startswith("#")]


@pytest.mark.parametrize("damage", ["chk_missing", "chk_header_cut", "chk_garbage", "state_step_mismatch"])
def test_segment_bad_older_checkpoint_changes_nothing(base, tmp_path, damage):
    """"旧 .chk 无法读回"= OpenMM loadCheckpoint 报错的情形。注意:2026-12-07 实测 Reference 的 .chk 截掉后 2/3 时
    loadCheckpoint 不报错、步数照对(OpenMM 不校验完整性)。2026-12-16 起 state.json 记文件大小与 sha256,截断由
    test_resume_files.py 覆盖。"""
    d = _copy(base, tmp_path)
    p = os.path.join(d, "checkpoint_100.chk")
    if damage == "chk_missing":
        os.remove(p)
    elif damage == "chk_header_cut":
        data = open(p, "rb").read()
        open(p, "wb").write(data[:10])
    elif damage == "chk_garbage":
        open(p, "wb").write(b"\x00garbage" * 50)
    else:  # state_100.json 指向第 200 步的 .chk:步数核对要拦下
        p = os.path.join(d, "state_100.json")
        st = json.load(open(p))
        st["checkpoint"] = "checkpoint_200.chk"
        json.dump(st, open(p, "w"))
    before = _snapshot(d)
    r, _ = _runner(d, resume_from=100)
    with pytest.raises(RuntimeError, match="nothing was changed"):
        r.run(TOTAL)
    assert _snapshot(d) == before  # state.json、较新快照、colvar / bias_versions 全部原样
    # 原来的较新恢复点仍可用:不带 resume_from 续跑到 TOTAL
    r2, ctx2 = _runner(d)
    r2.run(TOTAL)
    assert _steps(d) == list(range(0, TOTAL + 1, N))
    assert json.load(open(os.path.join(d, "state.json")))["step"] == TOTAL


def test_segment_fallback_ok_and_same_history(base, tmp_path):
    """正常回退:较新时间线清掉、输出截断;两份目录同样回退到 100 再跑到 TOTAL,结果逐位相同(同一 checkpoint、
    相同历史;"跑过的 Context"与"从 checkpoint 新建的 Context"可以不逐位相同,见 experiments/2026-11-27_resume_divergence)。"""
    outs = []
    for name in ("a", "b"):
        d = _copy(base, tmp_path, name)
        colvar_100 = [l for l in open(os.path.join(d, "colvar.dat")) if l.startswith("#") or int(l.split()[0]) <= 100]
        r, ctx = _runner(d, resume_from=100)
        assert r._start() == 100
        files = set(os.listdir(d))
        assert "checkpoint_200.chk" not in files and "state_200.json" not in files
        assert json.load(open(os.path.join(d, "state.json")))["step"] == 100
        assert open(os.path.join(d, "colvar.dat")).readlines() == colvar_100
        r.close()
        r2, ctx2 = _runner(d, resume_from=100)  # 新进程再走一遍:state.json 已是 100,不再回退
        r2.run(TOTAL)
        assert _steps(d) == list(range(0, TOTAL + 1, N))
        outs.append((_final(ctx2), open(os.path.join(d, "colvar.dat")).read(),
                     open(os.path.join(d, "bias_versions.jsonl")).read()))
    (xa, va), ca, ba = outs[0]
    (xb, vb), cb, bb = outs[1]
    assert np.array_equal(xa, xb) and np.array_equal(va, vb) and ca == cb and ba == bb


# ---- SidecarRunner:tables_<step>.npz

class _SC(SidecarRunner):
    resumed = None
    runner_kind = "segment"  # base 目录由 SegmentRunner 写(identity.json 的 run.runner = segment)

    def _resume(self, st):  # 只测 _start 的校验与切换;真实 _resume 要连 Sidecar
        type(self).resumed = st["step"]
        return st["step"]


def _add_sidecar(d, fmt):
    """给 state_100 / state_200 / state.json 补 sidecar 块。fmt = "npz"(2026-11-27 起)或 "json"(之前:表在 JSON 里)。"""
    for step in (100, 200):
        tab = np.arange(5, dtype=np.float64) + step
        sc = {"mode": "strict", "ckpt_step": step, "ckpt_seq": 1, "seq": 1, "pending": [], "applied_step": step,
              "segment_index": step // N, "state": {"schema": 2}}
        if fmt == "npz":
            np.savez(os.path.join(d, tables_file(step)), a0=tab)
            sc["tables"], sc["tables_file"] = {"mtd": {"$npz": "a0"}}, tables_file(step)
        else:
            sc["tables"] = {"mtd": tab.tolist()}
        for f in [f"state_{step}.json"] + (["state.json"] if step == 200 else []):
            p = os.path.join(d, f)
            st = json.load(open(p))
            st["sidecar"] = sc
            json.dump(st, open(p, "w"))


@pytest.mark.parametrize("damage", ["npz_missing", "npz_corrupt", "npz_key_missing", "no_sidecar_block"])
def test_sidecar_bad_tables_changes_nothing(base, tmp_path, damage):
    d = _copy(base, tmp_path)
    _add_sidecar(d, "npz")
    p = os.path.join(d, tables_file(100))
    if damage == "npz_missing":
        os.remove(p)
    elif damage == "npz_corrupt":
        data = open(p, "rb").read()
        open(p, "wb").write(data[: len(data) // 2])
    elif damage == "npz_key_missing":
        np.savez(p, a1=np.zeros(3))
    else:
        q = os.path.join(d, "state_100.json")
        st = json.load(open(q))
        del st["sidecar"]
        json.dump(st, open(q, "w"))
    before = _snapshot(d)
    _SC.resumed = None
    r, _ = _runner(d, cls=_SC, resume_from=100)
    with pytest.raises(RuntimeError, match="nothing was changed"):
        r._start()
    assert _SC.resumed is None and _snapshot(d) == before


@pytest.mark.parametrize("fmt", ["npz", "json"])
def test_sidecar_fallback_ok(base, tmp_path, fmt):
    d = _copy(base, tmp_path)
    _add_sidecar(d, fmt)
    _SC.resumed = None
    r, _ = _runner(d, cls=_SC, resume_from=100)
    assert r._start() == 100 and _SC.resumed == 100
    files = set(os.listdir(d))
    assert not {"checkpoint_200.chk", "state_200.json", tables_file(200)} & files
    st = json.load(open(os.path.join(d, "state.json")))
    assert st["step"] == 100 and ("tables_file" in st["sidecar"]) == (fmt == "npz")
    if fmt == "npz":
        assert tables_file(100) in files
