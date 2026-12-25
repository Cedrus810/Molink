"""SegmentRunner 的事件调度(2026-12-16;docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md 底座 TODO P0.3 的 SegmentRunner 部分)。

夹具同 test_local_tables(8 粒子真空链,Reference + Verlet,CV = 0-1 距离,local_tables 在 update 步沉积山丘)。
schedule = report 60 / update 100 / save 250(绝对步号)。判据(同 molink run 的 TestForceProviderEventSchedule):
- 一口气跑到 600:update(山丘)在 100…600 各一次,colvar 行在 0 与 60 的倍数,同一步顺序 report → update → save;
- 在 175 停下(不在 save 表上 → 额外快照,state.json 标 scheduled: false)、新建 Context 续到 600:山丘步号无遗漏无重复,
  colvar.dat / bias_versions.jsonl 逐字相同、最终表逐位相同,events.csv 只多 175 那一行额外快照;
- 续跑时改了调度(update 100 → 150):拒绝,输出目录逐字节不变;
- 不传 schedule:identity.json 里没有 run.schedule(旧输出照常续跑);自己改了 _run 的子类不接受 schedule
  (SidecarRunner 见 test_sidecar_schedule)。
"""
import json
import os

import numpy as np
import pytest

from molink.runtime.segment import SegmentRunner
from test_local_tables import Hills, Ident, Readout, Target, _context

SCHED = {"report": 60, "update": 100, "save": 250}


def _run(outdir, total, sched=SCHED, **kw):
    ctx, cv = _context()
    tgt = Target(cv)
    r = SegmentRunner(ctx, tgt, Readout(), Ident(), 50, outdir, local_tables=Hills(), async_checkpoint=False,
                      log=lambda m: None, schedule=sched, **kw)
    r.run(total)
    return tgt


def _rows(path, sep=None):
    return [ln.split(sep) for ln in open(path).read().splitlines() if ln and not ln.startswith(("#", "step,"))]


def _snapshot(d):
    return {f: open(os.path.join(d, f), "rb").read() for f in sorted(os.listdir(d))}


def test_schedule_continuous_vs_interrupted(tmp_path):
    a, b = str(tmp_path / "cont"), str(tmp_path / "split")
    t_a = _run(a, 600)
    vers = [json.loads(ln) for ln in open(os.path.join(a, "bias_versions.jsonl"))]
    assert [v["step"] for v in vers] == [0, 100, 200, 300, 400, 500, 600]
    assert [int(r[0]) for r in _rows(os.path.join(a, "colvar.dat"))] == list(range(0, 601, 60))
    ev = [tuple(r) for r in _rows(os.path.join(a, "events.csv"), ",")]
    at = lambda k: [e[1] for e in ev if int(e[0]) == k]  # noqa: E731
    assert at(300) == ["report", "update"] and at(500) == ["update", "save"]
    assert at(600) == ["report", "update", "save"]
    assert [e for e in ev if e[1] == "save"] == [("250", "save", ""), ("500", "save", ""),
                                                 ("600", "save", "unscheduled(end)")]
    assert json.load(open(os.path.join(a, "identity.json")))["run"]["schedule"] == SCHED

    _run(b, 175)
    st = json.load(open(os.path.join(b, "state.json")))
    assert (st["step"], st.get("scheduled")) == (175, False)
    t_b = _run(b, 600)
    for f in ("colvar.dat", "bias_versions.jsonl"):
        assert open(os.path.join(a, f)).read() == open(os.path.join(b, f)).read(), f
    assert np.array_equal(t_a.tables["metad"], t_b.tables["metad"])
    eb = [tuple(r) for r in _rows(os.path.join(b, "events.csv"), ",")]
    extra = [e for e in eb if e not in ev]
    assert extra == [("175", "save", "unscheduled(end)")]
    assert [e for e in eb if e != extra[0]] == ev


def test_schedule_change_refused(tmp_path):
    d = str(tmp_path / "out")
    _run(d, 175)
    before = _snapshot(d)
    with pytest.raises(ValueError, match="run.schedule"):
        _run(d, 600, sched={"report": 60, "update": 150, "save": 250})
    assert _snapshot(d) == before
    with pytest.raises(ValueError, match="run.schedule"):
        _run(d, 600, sched=None)        # 起跑时有调度,续跑不给:也是换了运行协议
    assert _snapshot(d) == before


def test_without_schedule_identity_unchanged(tmp_path):
    d = str(tmp_path / "plain")
    _run(d, 100, sched=None, checkpoint_every=2)
    idn = json.load(open(os.path.join(d, "identity.json")))
    assert "schedule" not in idn["run"] and not os.path.exists(os.path.join(d, "events.csv"))


def test_bad_schedules(tmp_path):
    ctx, cv = _context()
    for bad in ({"report": 10}, {"report": 0, "save": 10}, {"refresh": 5, "save": 10}):
        with pytest.raises(ValueError):
            SegmentRunner(ctx, Target(cv), Readout(), Ident(), 50, str(tmp_path / "x"), schedule=bad)
    with pytest.raises(ValueError, match="every_steps"):   # 轨迹帧要落在 report 步上
        SegmentRunner(ctx, Target(cv), Readout(), Ident(), 50, str(tmp_path / "y"), schedule=SCHED,
                      trajectory={"every_steps": 100})
    class OwnLoop(SegmentRunner):
        def _run(self, total_steps):
            pass
    with pytest.raises(ValueError, match="does not take a schedule"):
        OwnLoop(ctx, Target(cv), Readout(), Ident(), 50, str(tmp_path / "z"), schedule=SCHED)


def test_timings_file_only_with_profiled_modules(tmp_path, monkeypatch):
    """2026-12-22:有开了计时的 MOLINKForce 时 run() 结束写 timings.json;没有时没有这个文件。"""
    from molink.forces import timings
    _run(str(tmp_path / "off"), 100)
    assert not (tmp_path / "off" / "timings.json").exists()
    fake = [{"force": 0, "force_group": 0, "samples": 3, "total_us": {"mean": 5.0}, "modules_us": {"mean": 4.0}, "overlap": 1.0,
             "modules": [{"module": 0, "library": "x.so", "time_us": {"mean": 4.0, "p95": 4.5}}]}]
    monkeypatch.setattr(timings, "collect", lambda c, reset=False: fake)
    _run(str(tmp_path / "on"), 100)
    import json
    assert json.load(open(tmp_path / "on" / "timings.json"))["forces"] == fake
