"""SidecarRunner 的事件调度(2026-12-22;docs/DESIGN_2026-12-18_DECLARATIVE_COMPOSITION_AND_AUTO_SCHEDULE.md §3.5,D1)。
夹具与逐位判据同 test_runtime_sidecar(Reference,参照 = 进程内 SegmentRunner 用同一个调度)。report 60 / update 100 / save 250,
跑到 600;中断 = 在 175(不在任何事件步上)停下、新建 Context 与 Sidecar 续跑。"""
import json
import os

import numpy as np
import pytest

from helpers import DictIdentity, DistReadout, ParamTarget, RampSchedule
from molink.runtime.interfaces import MethodSpec
from molink.runtime.segment import SegmentRunner
from molink.runtime.sidecar_runner import SidecarRunner
from test_runtime_sidecar import BIAS, N, _cfg, _final, _outdir, _read, _same_as, _setup

SCHED = {"report": 60, "update": 100, "save": 250}
END = 600


def _run(d, *totals, sched=SCHED, spec=None, stride=2, mode="strict", local=False):
    cfg = _cfg({"update_stride": stride})
    for total in totals:
        ctx = _setup(cfg)
        a = (ctx, ParamTarget(), DistReadout(), DictIdentity(BIAS), N, d)
        kw = dict(run_id="E", checkpoint_every=3, config=cfg, schedule=sched)
        r = SegmentRunner(*a, local_schedule=RampSchedule(BIAS), **kw) if local else \
            SidecarRunner(*a, spec=spec or MethodSpec("schedule"), mode=mode, **kw)
        r.run(total)
    return _final(ctx)


def _log(d, f):
    return [{k: v for k, v in json.loads(ln).items() if k not in ("seq", "sample_seq")} for ln in open(os.path.join(d, "sidecar", f))]


def _events(d):
    return [tuple(ln.split(",")) for ln in _read(d, "events.csv").splitlines()[1:]]


def test_strict_equals_local_and_resume():
    dl, ds, dr = _outdir("E_L"), _outdir("E_S"), _outdir("E_R")
    pl, ps, pr = _run(dl, END, local=True), _run(ds, END), _run(dr, 175, END)
    _same_as(dl, pl, ds, ps, "scheduled strict sidecar vs scheduled local run")
    _same_as(dl, pl, dr, pr, "stopped at 175 and resumed")
    for f in ("samples.jsonl", "results.jsonl", "commits.jsonl"):  # 只有消息序号不同:175 那次额外快照占了一个
        assert _log(ds, f) == _log(dr, f), f
    assert _events(ds) == _events(dl)
    assert [e for e in _events(dr) if e[0] != "175"] == _events(ds)
    got = [json.loads(ln) for ln in open(os.path.join(ds, "sidecar", "samples.jsonl"))]
    want = sorted({0, *range(60, END + 1, 60), *range(100, END + 1, 100)})
    assert [g["step"] for g in got] == want
    assert json.load(open(os.path.join(ds, "identity.json")))["run"]["schedule"] == SCHED
    before = {f: open(os.path.join(dr, f), "rb").read() for f in os.listdir(dr) if os.path.isfile(os.path.join(dr, f))}
    with pytest.raises(ValueError, match="run.schedule"):
        _run(dr, END + 100, sched={**SCHED, "report": 50})
    assert before == {f: open(os.path.join(dr, f), "rb").read() for f in before}


def test_lag1_commits_one_step_later():
    """lag 1:update 步 b 的结果在 b + 1 生效;在 600(也是 update 步)停下时未提交的那次随 checkpoint 保存,续跑补上。"""
    a, b = _outdir("E_lag"), _outdir("E_lag_R")
    spec = MethodSpec("schedule", lag=1)
    pa, pb = _run(a, 700, spec=spec), _run(b, 175, 600, 700, spec=spec)
    assert all(np.array_equal(x, y) for x, y in zip(pa, pb))
    for f in ("colvar.dat", "bias_versions.jsonl"):
        assert _read(a, f) == _read(b, f), f
    steps = [json.loads(ln)["step"] for ln in open(os.path.join(a, "bias_versions.jsonl"))]
    assert steps == [0] + [k + 1 for k in range(100, 401, 100)]  # RampSchedule 在 400 步后不再变


def test_async_loses_no_sample():
    d = _outdir("E_async")
    _run(d, 175, END, mode="async")
    got = [json.loads(ln)["step"] for ln in open(os.path.join(d, "sidecar", "samples.jsonl"))]
    assert got == sorted({0, *range(60, END + 1, 60), *range(100, END + 1, 100)})
    assert json.load(open(os.path.join(d, "state.json")))["sidecar"]["pending"] == []


def test_update_period_must_match_what_the_method_is_told(tmp_path):
    def rule(n, stride):
        assert n * stride == 100

    def make(sched, spec=MethodSpec("schedule"), stride=2):
        cfg = _cfg({"update_stride": stride})
        return SidecarRunner(_setup(cfg), ParamTarget(), DistReadout(), DictIdentity(BIAS), N, str(tmp_path / "x"), spec=spec,
                             config=cfg, schedule=sched)
    make(SCHED)
    make({**SCHED, "update": [100, 350]})  # 没有固定周期约束的方法可以给步号表
    with pytest.raises(ValueError, match="update 150 != segment_steps 50 \\* update_stride 2"):
        make({**SCHED, "update": 150})
    with pytest.raises(ValueError, match="fixed update period"):
        make({**SCHED, "update": [100, 350]}, MethodSpec("schedule", update_stride_rule=rule))
    with pytest.raises(ValueError, match="needs 'update'"):
        make({"report": 60, "save": 250})


def test_own_loop_refused(tmp_path):
    class Own(SidecarRunner):
        def _run(self, total_steps):
            pass
    cfg = _cfg({"update_stride": 2})
    with pytest.raises(ValueError, match="does not take a schedule"):
        Own(_setup(cfg), ParamTarget(), DistReadout(), DictIdentity(BIAS), N, str(tmp_path / "x"), spec=MethodSpec("schedule"),
            config=cfg, schedule=SCHED)
