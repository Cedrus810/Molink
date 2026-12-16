"""提交前检查（2026-12-08，molink.runtime.commit_checks）：检查在某个边界抛错时，这一段不写 colvar 行、不写 checkpoint，
state.json 停在上一个 checkpoint，之后从那里续跑。夹具：tests/runtime/helpers.py 的 Reference 链。"""
import json
import os

import pytest

from helpers import DictIdentity, DistReadout, ParamTarget, RampSchedule, build_context
from molink.runtime import commit_checks
from molink.runtime.segment import SegmentRunner

N = 50
BIAS = {"name": "us", "kind": "harmonic", "cvs": ["d"], "kappa": [200.0],
        "update_schedule": [{"step": 0, "at": [-1.2]}, {"step": 400, "at": [1.0]}]}


def _runner(d):
    _, ctx = build_context(at0=-1.2)
    return SegmentRunner(ctx, ParamTarget(), DistReadout(), DictIdentity(BIAS), N, d, run_id="cc", checkpoint_every=1,
                         local_schedule=RampSchedule(BIAS), async_checkpoint=False, log=lambda m: None)


@pytest.fixture
def failing_at():
    calls = {"n": 0, "fail_at": None}

    def check():
        calls["n"] += 1
        if calls["n"] == calls["fail_at"]:
            raise RuntimeError("injected: module reported a bad result")
    commit_checks.register("test", check)
    yield calls
    commit_checks.unregister("test")


def _steps(d):
    return [int(l.split()[0]) for l in open(os.path.join(d, "colvar.dat")) if not l.startswith("#")]


def test_registry():
    seen = []
    commit_checks.register("a", lambda: seen.append(1))
    commit_checks.register("a", lambda: seen.append(2))  # 同一 key 只登记一次
    commit_checks.run()
    assert seen == [1]
    commit_checks.unregister("a")
    commit_checks.run()
    assert seen == [1] and "a" not in commit_checks.registered()


def test_segment_runner_stops_before_commit(tmp_path, failing_at):
    d = str(tmp_path / "run")
    failing_at["fail_at"] = 3  # 第 3 个边界（第 150 步）
    with pytest.raises(RuntimeError, match="injected"):
        _runner(d).run(200)
    assert _steps(d) == [0, 50, 100]
    assert json.load(open(os.path.join(d, "state.json")))["step"] == 100
    assert not os.path.exists(os.path.join(d, "checkpoint_150.chk"))
    failing_at["fail_at"] = None
    _runner(d).run(200)  # 续跑：从 100 继续
    assert _steps(d) == [0, 50, 100, 150, 200]


def test_cli_force_provider_stops_before_commit(tmp_path, failing_at):
    from molink.cli import main
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ip = str(tmp_path / "inst.json")
    json.dump({"k": 200.0}, open(ip, "w"))
    out = str(tmp_path / "out")
    failing_at["fail_at"] = 2  # 第 2 个报告点（第 100 步）
    argv = ["run", "--manifest", os.path.join(root, "molink", "forces", "manifests", "demo_harmonic.yaml"),
            "--instance", ip, "--driver", "molink.runtime.demo:build_force_provider_md", "--out", out]
    assert main(argv + ["--total-steps", "150"]) == 1
    rows = open(os.path.join(out, "energies.csv")).read().strip().splitlines()[1:]
    assert [int(r.split(",")[0]) for r in rows] == [50]
    assert json.load(open(os.path.join(out, "state.json")))["step"] == 50



def test_scoped_checks_only_run_for_their_context():
    """2026-12-16(P1.1):register(..., scope=tag) 的检查只在 run(scopes) 含这个 tag 时跑;不带作用域的总跑;run() 跑全部。"""
    import pytest
    from molink.runtime import commit_checks as cc
    calls = []

    def bad():
        calls.append("A")
        raise RuntimeError("A broke")
    cc.register(("t", "A"), bad, scope="tag-A")
    cc.register(("t", "B"), lambda: calls.append("B"), scope="tag-B")
    cc.register(("t", "G"), lambda: calls.append("G"))
    try:
        cc.run({"tag-B"})
        assert calls == ["B", "G"]
        with pytest.raises(RuntimeError, match="A broke"):
            cc.run({"tag-A"})
        with pytest.raises(RuntimeError):
            cc.run()
    finally:
        for k in ("A", "B", "G"):
            cc.unregister(("t", k))
