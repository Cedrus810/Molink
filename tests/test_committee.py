"""多模型集成的配置与输出(docs/DESIGN_2026-12-22_COMMITTEE.md);GPU 端到端在 experiments/2026-12-22_committee。"""
import csv
import types

import numpy as np
import pytest

from molink import compose
from molink.forces import committee, hamiltonian
from molink.runtime.events import ORDER_OBSERVE, EventSchedule


def _spec(**c):
    comp = lambda i: {"id": i, "manifest": "jax_mlp", "instance": {"model_dir": "/m"}}  # noqa: E731
    return {"molink_compose": 1, "components": [comp("a"), comp("b")], "committee": {"every": 10, **c}}


def test_spec():
    s = compose.load_spec(_spec(select={"metric": "max", "above": 50}))
    assert s["committee"] == {"every": 10, "drive": "mean", "select": {"metric": "max", "above": 50.0}} and s["execution"]["statistics"]
    assert compose.load_spec(s)["committee"] == s["committee"]
    assert compose.load_spec(_spec())["committee"]["select"] is None   # 没有缺省阈值
    for bad, msg in (({"every": 0}, "period 0"), ({"drive": "best"}, "mean or weights"), ({"select": {"metric": "max"}}, "select must be"),
                     ({"select": {"metric": "mean", "above": 1.0}}, "select must be"), ({"threshold": 1}, "unknown keys")):
        with pytest.raises(ValueError, match=msg):
            compose.load_spec(_spec(**bad))


def test_observe_is_an_event_of_its_own():
    e = EventSchedule({"report": 20, "observe": 10, "save": 20}, ORDER_OBSERVE)
    assert e.events_at(20) == ["report", "observe", "save"] and e.events_at(10) == ["observe"] and e.next_after(0) == 10
    with pytest.raises(ValueError, match="unknown event"):   # 别的 runner 不认识它,不静默忽略
        EventSchedule({"observe": 10, "save": 20})


class _Context:
    def getState(self, **_k):
        import openmm as mm
        import openmm.unit as u
        return types.SimpleNamespace(getPositions=lambda asNumpy: np.ones((3, 3)) * u.nanometer,
                                     getPeriodicBoxVectors=lambda asNumpy: np.eye(3) * u.nanometer, mm=mm)


def _observed(monkeypatch):
    dev = {"now": 1.0}

    def observe(_c):
        d = np.array([0.0, dev["now"], 0.0])
        return [{"force_group": 1, "statistics": {"models": {"deviation": d, "mean_forces": np.zeros((3, 3)), "max": float(d.max()), "max_atom": 1,
                                                             "rms": float(np.sqrt((d ** 2).mean())), "term_energies": np.array([1.0, 3.0])}}}]
    monkeypatch.setattr(hamiltonian, "observe", observe)
    return dev


def test_rows_frames_and_resume(tmp_path, monkeypatch):
    dev = _observed(monkeypatch)
    w = committee.Watcher(_Context(), str(tmp_path), {"metric": "max", "above": 2.0})
    w.start(0)
    for step, x in ((10, 1.0), (20, 3.0), (30, 2.0), (40, 5.0)):
        dev["now"] = x
        assert w.observe(step) == (x > 2.0)
    rows = (tmp_path / "deviation.csv").read_text().splitlines()
    assert len(rows) == 5 and rows[2].split(",")[:2] == ["20", "1"] and rows[2].split(",")[4:8] == ["1", "2.0", "1.0", "1"]
    f = committee.load_selected(str(tmp_path))
    assert [int(x["step"]) for x in f] == [20, 40] and f[0]["positions"].shape == (3, 3) and f[1]["deviation"][1] == 5.0
    w.start(30)    # 从第 30 步的恢复点续跑:40 的行和构型不属于这条时间线
    assert [r.split(",")[0] for r in (tmp_path / "deviation.csv").read_text().splitlines()[1:]] == ["10", "20", "30"]
    assert [int(x["step"]) for x in committee.load_selected(str(tmp_path))] == [20]
    w.start(0)     # 新开跑
    assert committee.load_selected(str(tmp_path)) == [] and (tmp_path / "deviation.csv").read_text() == committee.HEADER


def test_no_statistics_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(hamiltonian, "observe", lambda c: [])
    w = committee.Watcher(_Context(), str(tmp_path))
    w.start(0)
    with pytest.raises(ValueError, match="no MOLINKForce"):
        w.observe(10)


def test_several_statistics_are_all_saved(tmp_path, monkeypatch):
    def st(x):
        return {"deviation": np.full(3, x), "mean_forces": np.full((3, 3), x), "max": x, "max_atom": 0, "rms": x, "term_energies": np.array([x, x])}
    # 同一个 force group 两项统计;同组另一个 MOLINKForce 里又有同名的一项;名字里有逗号
    monkeypatch.setattr(hamiltonian, "observe", lambda c: [{"force_group": 1, "statistics": {"a,b": st(3.0), "c": st(4.0)}},
                                                           {"force_group": 1, "statistics": {"c": st(5.0)}}, {"force_group": 2, "statistics": {"c": st(1.0)}}])
    w = committee.Watcher(_Context(), str(tmp_path), {"metric": "max", "above": 2.0})
    w.start(0)
    assert w.observe(10)
    f, = committee.load_selected(str(tmp_path))
    assert {k: v[0] for k, v in f.items() if k.endswith("/deviation")} == {"group1/a,b/deviation": 3.0, "group1/c/deviation": 4.0, "group1/c#2/deviation": 5.0}
    rows = list(csv.DictReader(open(tmp_path / "deviation.csv")))
    assert [(r["force_group"], r["statistics"], r["selected"]) for r in rows] == [("1", "a,b", "1"), ("1", "c", "1"), ("1", "c#2", "1"), ("2", "c", "0")]
    w.select["above"] = 4.5      # 只选中一项:不加前缀,由 statistics 与 force_group 说明是哪一项
    w.observe(20)
    f = committee.load_selected(str(tmp_path))[1]
    assert str(f["statistics"]) == "c#2" and int(f["force_group"]) == 1 and f["deviation"][0] == 5.0
