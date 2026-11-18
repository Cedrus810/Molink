"""startup.reuse: resident(契约 §3.9:一个作业只起一次进程,连续接任务)。2026-11-15,Claude。

用户:"常驻进程 resident 做  毕竟 jaxpbsa是 一个在线的 东西"。假分析器、无 GPU。
"""
from __future__ import annotations

import copy
import csv
from types import SimpleNamespace

import numpy as np
import pytest

from molink.observer import reporter as runtime
from molink.observer.reporter import ObserverReporter, resident_workers, shutdown_resident_workers
from test_observer_runtime import MANIFEST, State, make_instance

RESIDENT = copy.deepcopy(MANIFEST)
RESIDENT["startup"] = {"reuse": "resident"}
COORDS = np.array([[0., 0., 0.], [2., 0., 0.]])


@pytest.fixture(autouse=True)
def clean_pool():
    shutdown_resident_workers(timeout=20)
    yield
    shutdown_resident_workers(timeout=20)


def _one_frame(manifest, inst, step=500):
    with ObserverReporter(manifest, inst) as rep:
        rep.report(SimpleNamespace(currentStep=step), State(COORDS))
    return rep


def test_same_config_reuses_process_and_analyzer(tmp_path):
    r1 = _one_frame(RESIDENT, make_instance(tmp_path, {"margin_flag": 0.5}, out=tmp_path / "a.csv"))
    assert r1.worker_pid in resident_workers() and not r1.worker_reused and r1.worker_builds == 1
    r2 = _one_frame(RESIDENT, make_instance(tmp_path, {"margin_flag": 0.5}, out=tmp_path / "b.csv"),
                    step=1000)
    assert r2.worker_pid == r1.worker_pid and r2.worker_from_pool
    assert r2.worker_reused and r2.worker_builds == 1          # 没有重建分析器
    assert r2.latest_result["e_coul_rl"] == pytest.approx(2.0) and r2.latest_result["step"] == 1000
    for name, step in (("a.csv", "500"), ("b.csv", "1000")):    # 各自的结果文件
        with (tmp_path / name).open() as h:
            assert [row["step"] for row in csv.DictReader(h)] == [step]
    process = r2._process
    assert process.poll() is None                              # close 后进程仍在(回池)
    shutdown_resident_workers(timeout=20)
    assert process.wait(timeout=20) == 0 and resident_workers() == []


def test_config_change_rebuilds_in_same_process(tmp_path):
    r1 = _one_frame(RESIDENT, make_instance(tmp_path, {"margin_flag": 0.5}, out=tmp_path / "a.csv"))
    r2 = _one_frame(RESIDENT, make_instance(tmp_path, {"margin_flag": 0.6}, out=tmp_path / "b.csv"))
    assert r2.worker_pid == r1.worker_pid and not r2.worker_reused and r2.worker_builds == 2


def test_failed_worker_is_not_pooled(tmp_path):
    rep = ObserverReporter(RESIDENT, make_instance(tmp_path, {"failure": "compute"}))
    rep.report(SimpleNamespace(currentStep=500), State(COORDS))
    with pytest.raises(RuntimeError, match="analysis failed"):
        rep.close(timeout=20)
    assert rep._process.poll() is not None and rep.worker_pid not in resident_workers()
    r2 = _one_frame(RESIDENT, make_instance(tmp_path, out=tmp_path / "b.csv"))
    assert r2.worker_pid != rep.worker_pid and not r2.worker_from_pool


def test_concurrent_resident_reporters_use_separate_processes(tmp_path):
    a = ObserverReporter(RESIDENT, make_instance(tmp_path, out=tmp_path / "a.csv"))
    b = ObserverReporter(RESIDENT, make_instance(tmp_path, out=tmp_path / "b.csv"))
    try:
        assert a.worker_pid != b.worker_pid
    finally:
        a.close(timeout=20)
        b.close(timeout=20)
    assert sorted(resident_workers()) == sorted([a.worker_pid, b.worker_pid])


def test_environment_change_does_not_reuse(tmp_path):
    r1 = _one_frame(RESIDENT, make_instance(tmp_path, out=tmp_path / "a.csv"))
    m2 = copy.deepcopy(RESIDENT)
    m2["process"]["cpu_threads"] = 2                               # 线程环境变量不同 → 不能复用
    r2 = _one_frame(m2, make_instance(tmp_path, out=tmp_path / "b.csv"))
    assert r2.worker_pid != r1.worker_pid and not r2.worker_from_pool
    assert sorted(resident_workers()) == sorted([r1.worker_pid, r2.worker_pid])


def test_per_run_is_not_pooled(tmp_path):
    rep = _one_frame(MANIFEST, make_instance(tmp_path))
    assert not rep.resident and rep._process.poll() == 0 and resident_workers() == []


def test_meta_records_startup_mode(tmp_path):
    import json
    out = tmp_path / "m.csv"
    _one_frame(RESIDENT, make_instance(tmp_path, out=out))
    meta = json.loads((tmp_path / "m.csv.meta.json").read_text())
    assert meta["startup"]["reuse"] == "resident" and meta["startup"]["worker_pid"] in resident_workers()
