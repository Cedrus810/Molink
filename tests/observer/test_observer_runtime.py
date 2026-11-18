"""步 2 验收:把 JAXPBSA tests/test_online_async.py 里与算法无关的行为测试
照搬一遍(假分析器、无 GPU),对应关系写在各测试 docstring;外加 POC 特有的
信封(不传 pickle)、字段检查、meta 标注测试。"""

from __future__ import annotations

import csv
import gc
import json
import socket
import time
import warnings
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from openmm import unit

from molink.observer.channel import Wire
from molink.observer.manifest_v02 import load_manifest
from molink.observer.reporter import ObserverReporter, _worker_environment

MANIFEST = load_manifest(
    Path(__file__).resolve().parents[2] / "molink" / "observer" / "manifests" / "fake_observer.yaml")


def make_instance(tmp_path, config=None, **over):
    if tmp_path is None:
        import tempfile
        tmp_path = Path(tempfile.mkdtemp(prefix="molink_poc_test_"))
    inst = {
        "interval_steps": over.pop("interval_steps", 500),
        "max_pending": over.pop("max_pending", 2),
        "on_backlog": over.pop("on_backlog", "error"),
        "on_violation": over.pop("on_violation", "flag"),
        "atoms": {"indices": over.pop("indices", [0, 1])},
        "outputs": {"records": {"path": str(over.pop("out", tmp_path / "out.csv"))}},
        "module": {"config": dict(config or {})},
    }
    assert not over, over
    return inst


class State:
    def __init__(self, coords, time_ps=2.0):
        self.coords, self.time_ps = coords, time_ps

    def getPositions(self, asNumpy=False):
        return unit.Quantity(self.coords, unit.angstrom)

    def getTime(self):
        return unit.Quantity(self.time_ps, unit.picosecond)


def wait_started(marker):
    deadline = time.monotonic() + 10
    while not marker.exists():
        assert time.monotonic() < deadline, "worker did not begin the analysis"
        time.sleep(0.01)


# --- POC 特有:信封 ------------------------------------------------------


def test_wire_roundtrip_no_pickle():
    a, b = socket.socketpair()
    wa, wb = Wire(a), Wire(b)
    wa.send({"type": "frame", "seq": 7, "step": 42, "submitted": 1.5,
             "shape": [2, 3], "dtype": "<f8"},
            payload=np.arange(6, dtype="<f8").tobytes())
    header, payload = wb.recv()
    assert header == {"type": "frame", "seq": 7, "step": 42, "submitted": 1.5,
                      "shape": [2, 3], "dtype": "<f8"}  # 版本号已剥掉
    assert np.frombuffer(payload, dtype="<f8").tolist() == list(range(6))
    wb.send({"type": "record", "ok": True, "flag": None})
    header, payload = wa.recv()
    assert header["ok"] is True and header["flag"] is None and payload == b""
    wa.close(); wb.close()


def test_first_frame_field_mismatch_is_reported(tmp_path):
    for mode, bad in (("extra", "stray_field"), ("missing", "delta_g_mmpbsa")):
        rep = ObserverReporter(
            MANIFEST, make_instance(tmp_path, {"fields_mode": mode},
                                    out=tmp_path / f"{mode}.csv"))
        rep.report(SimpleNamespace(currentStep=500),
                   State(np.array([[0., 0., 0.], [2., 0., 0.]])))
        with pytest.raises(RuntimeError, match=bad):
            rep.close(timeout=20)
        rep.close(timeout=20)  # 报错后幂等,只收尾
        assert rep._process.poll() is not None


def test_meta_json_annotates_policy(tmp_path):
    out = tmp_path / "meta.csv"
    with ObserverReporter(MANIFEST, make_instance(tmp_path, out=out,
                                                  interval_steps=500)) as rep:
        rep.report(SimpleNamespace(currentStep=500),
                   State(np.array([[0., 0., 0.], [2., 0., 0.]])))
    meta = json.loads(Path(str(out) + ".meta.json").read_text())
    assert meta["kind"] == "observer"
    assert meta["timing"] == {"policy": "lagged", "interval_steps": 500,
                              "max_pending": 2, "on_backlog": "error"}
    assert meta["manifest"] == {"name": "fake_observer", "version": "0.1.0"}
    assert meta["worker_config"]["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert meta["final"]["n_submitted"] == 1 and meta["final"]["n_reports"] == 1


# --- 照搬 jaxpbsa:test_report_returns_before_analysis... (1/14) ----------


def test_report_returns_before_analysis_and_preserves_snapshot(tmp_path):
    gate, marker = tmp_path / "gate", tmp_path / "started"
    path = tmp_path / "async.csv"
    rep = ObserverReporter(
        MANIFEST, make_instance(tmp_path, {"gate": str(gate), "started": str(marker)},
                                indices=[0, 2], max_pending=2, out=path))
    sim = SimpleNamespace(currentStep=1000)
    coords = np.array([[0., 0., 0.], [999., 999., 999.], [2., 0., 0.]])
    try:
        rep.report(sim, State(coords))
        wait_started(marker)
        assert rep.n_reports == 0 and rep.pending == 1
        # 分析被门控住时 MD 可以继续步进;源存储随即被复用
        sim.currentStep = 1200
        coords[:] += 7.0
        assert rep.describeNextReport(sim) == (300, True, False, False, False, False)
        gate.touch()
        sim.currentStep = 1500
        rep.report(sim, State(coords, time_ps=3.0))
    finally:
        gate.touch()
        rep.close(timeout=20)
    assert rep.n_submitted == rep.n_reports == 2 and rep.pending == 0
    assert rep.latest_result["step"] == 1500
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["step"]) for row in rows] == [1000, 1500]
    assert [float(row["time_ps"]) for row in rows] == [2.0, 3.0]
    assert float(rows[0]["e_coul_rl"]) == 2.0
    assert float(rows[1]["e_coul_rl"]) == 44.0
    assert all(float(row["latency_s"]) >= float(row["analysis_s"]) for row in rows)
    # 结果到达与第二次 report 的 poll 是两个线程,collected_at_step 记录
    # 的是 pump 写盘那一刻父进程的 MD 步数,两个值都可能
    assert int(rows[0]["collected_at_step"]) in (1200, 1500)
    assert rep._process.poll() == 0 and not rep._thread.is_alive()
    assert not rep._finalizer.alive
    rep.close()  # 幂等;不产生重复行
    with path.open() as handle:
        assert len(list(csv.DictReader(handle))) == 2


# (2/14)
def test_latency_uses_shared_clock_despite_parent_perf_counter_offset(monkeypatch):
    counter = time.perf_counter
    monkeypatch.setattr(time, "perf_counter", lambda: counter() + 1_000_000)
    with ObserverReporter(MANIFEST, make_instance(None)) as rep:
        rep.report(SimpleNamespace(currentStep=500),
                   State(np.array([[0., 0., 0.], [2., 0., 0.]])))
    result = rep.latest_result
    assert 0 <= result["queue_wait_s"] < 60
    assert 0 <= result["analysis_s"] <= result["latency_s"] < 60


# (3/14)
def test_abandoned_reporter_warns_and_requests_nonblocking_drain(tmp_path):
    gate, marker = tmp_path / "gate", tmp_path / "started"
    path = tmp_path / "abandoned.csv"
    rep = ObserverReporter(
        MANIFEST, make_instance(tmp_path, {"gate": str(gate), "started": str(marker)},
                                out=path))
    thread, process = rep._thread, rep._process
    reference = weakref.ref(rep)
    try:
        rep.report(SimpleNamespace(currentStep=500),
                   State(np.array([[0., 0., 0.], [2., 0., 0.]])))
        wait_started(marker)
        with pytest.warns(ResourceWarning, match="without close.*1 pending frames"):
            del rep
            gc.collect()
        assert reference() is None  # pump/finalizer 不得保活 reporter
        assert thread.is_alive() and process.poll() is None  # GC 不阻塞、不杀进程
    finally:
        gate.touch()
        thread.join(20)
    assert not thread.is_alive() and process.poll() == 0
    with path.open() as handle:
        assert len(list(csv.DictReader(handle))) == 1  # pump 不等用户 poll 就落盘


# (4/14)
def test_abandoned_idle_reporter_exits_without_pending_warning():
    rep = ObserverReporter(MANIFEST, make_instance(None))
    thread, process = rep._thread, rep._process
    reference = weakref.ref(rep)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        del rep
        gc.collect()
        thread.join(20)
    assert reference() is None
    assert not thread.is_alive() and process.poll() == 0
    assert not [item for item in caught if issubclass(item.category, ResourceWarning)]


# (5/14)
def test_context_exit_timeout_keeps_worker_alive_and_is_retryable(tmp_path):
    gate, marker = tmp_path / "gate", tmp_path / "started"
    rep = ObserverReporter(
        MANIFEST, make_instance(tmp_path, {"gate": str(gate), "started": str(marker)}),
        close_timeout=0.02)
    try:
        with pytest.raises(TimeoutError, match="draining"):
            with rep:
                rep.report(SimpleNamespace(currentStep=500),
                           State(np.array([[0., 0., 0.], [2., 0., 0.]])))
                wait_started(marker)
        assert rep._process.poll() is None
    finally:
        gate.touch()
        rep.close(timeout=20)
    assert rep.pending == 0 and not rep._finalizer.alive


# (6/14)
@pytest.mark.parametrize("timeout", [-1, float("inf"), float("nan")])
def test_invalid_context_close_timeout_is_rejected(timeout):
    with pytest.raises(ValueError, match="close_timeout"):
        ObserverReporter(MANIFEST, make_instance(None), close_timeout=timeout)


# (7/14)
@pytest.mark.parametrize("policy", ["error", "skip"])
def test_bounded_backlog_is_explicit_and_close_timeout_is_retryable(tmp_path, policy):
    gate, marker = tmp_path / "gate", tmp_path / "started"
    rep = ObserverReporter(
        MANIFEST, make_instance(tmp_path, {"gate": str(gate), "started": str(marker)},
                                max_pending=1, on_backlog=policy))
    sim = SimpleNamespace(currentStep=500)
    state = State(np.array([[0., 0., 0.], [2., 0., 0.]]))
    try:
        rep.report(sim, state)
        wait_started(marker)
        sim.currentStep = 1000
        if policy == "error":
            with pytest.raises(RuntimeError, match="observer backlog"):
                rep.report(sim, state)
        else:
            with pytest.warns(RuntimeWarning, match="skipped"):
                rep.report(sim, state)
            assert rep.n_skipped == 1
        assert rep.n_submitted == 1
        with pytest.raises(TimeoutError, match="draining"):
            rep.close(timeout=0.02)
        assert rep._process.poll() is None
    finally:
        gate.touch()
        rep.close(timeout=20)
    assert rep.n_reports == 1 and rep.pending == 0


# (8/14)
@pytest.mark.parametrize("failure, message", [
    ("compute", "analysis failed"), ("crash", "17|EOFError"),
    ("margin", "step 500.*margin"),
])
def test_worker_failures_propagate_and_process_is_reaped(failure, message):
    rep = ObserverReporter(
        MANIFEST, make_instance(None, {"failure": failure}, on_violation="raise"))
    rep.report(SimpleNamespace(currentStep=500),
               State(np.array([[0., 0., 0.], [2., 0., 0.]])))
    with pytest.raises(RuntimeError, match=message):
        rep.close(timeout=20)
    assert rep._process.poll() is not None and not rep._thread.is_alive()


# (9/14)
def test_initialization_error_reaches_parent():
    with pytest.raises(RuntimeError, match="invalid analyzer configuration"):
        ObserverReporter(MANIFEST, make_instance(None, {"failure": "init"}))


# (10/14;落盘改在父进程 pump 线程,行为不变:不等用户 poll 就持久化)
def test_violation_is_persisted_without_parent_poll(tmp_path):
    path = tmp_path / "flag.csv"
    rep = ObserverReporter(
        MANIFEST, make_instance(tmp_path, {"failure": "margin"}, out=path))
    try:
        rep.report(SimpleNamespace(currentStep=500),
                   State(np.array([[0., 0., 0.], [2., 0., 0.]])))
        deadline = time.monotonic() + 10
        while not path.exists() or path.stat().st_size == 0:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 1 and float(rows[0]["margin_A"]) < 0
        assert rows[0]["flag"]  # flag 模式:列里留痕
        assert rep.n_reports == 0  # MD 回调之间结果已持久化
    finally:
        rep.close(timeout=20)
    assert rep.n_flagged == 1


# (11/14)
def test_worker_environment_isolated_and_requires_mps(monkeypatch):
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    env = _worker_environment({"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}, 1)
    assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert env["OMP_NUM_THREADS"] == "1"
    assert os_env("XLA_PYTHON_CLIENT_PREALLOCATE") == "true"  # 不泄漏回父进程
    assert os_env("OMP_NUM_THREADS") == "8"
    monkeypatch.setattr("molink.observer.reporter.shutil.which", lambda name: None)
    with pytest.raises(RuntimeError, match="MPS requested"):
        _worker_environment(None, 1, 20, 1)
    with pytest.raises(ValueError, match="mps_thread_percentage"):
        _worker_environment(None, 1, 0)


def os_env(key):
    import os
    return os.environ[key]


# (12/14)
def test_mps_limits_apply_only_to_worker(monkeypatch):
    monkeypatch.setattr("molink.observer.reporter.shutil.which",
                        lambda name: "/fake/mps-control")
    monkeypatch.setattr("molink.observer.reporter.subprocess.run",
                        lambda *a, **kw: SimpleNamespace(returncode=0))
    monkeypatch.delenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", raising=False)
    monkeypatch.delenv("CUDA_MPS_CLIENT_PRIORITY", raising=False)
    env = _worker_environment(None, 1, 20, 1)
    assert env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "20"
    assert env["CUDA_MPS_CLIENT_PRIORITY"] == "1"
    import os
    assert "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE" not in os.environ
    assert "CUDA_MPS_CLIENT_PRIORITY" not in os.environ


# (13/14)
def test_missing_mps_daemon_and_process_launch_failures_are_clear(monkeypatch):
    monkeypatch.setattr("molink.observer.reporter.shutil.which",
                        lambda name: "/fake/mps-control")
    monkeypatch.setattr("molink.observer.reporter.subprocess.run",
                        lambda *a, **kw: SimpleNamespace(returncode=1))
    with pytest.raises(RuntimeError, match="daemon is unavailable"):
        ObserverReporter(MANIFEST, make_instance(None), mps_thread_percentage=20)

    def cannot_launch(*args, **kwargs):
        raise FileNotFoundError("Python executable missing")

    monkeypatch.setattr("molink.observer.reporter.subprocess.Popen", cannot_launch)
    with pytest.raises(FileNotFoundError, match="Python executable missing"):
        ObserverReporter(MANIFEST, make_instance(None))


# (14/14)
def _two_atom_system():
    import openmm as mm
    from openmm import app

    topology, system = app.Topology(), mm.System()
    nonbonded = mm.NonbondedForce()
    for chain_id, charge in (("A", 1.0), ("B", -1.0)):
        residue = topology.addResidue("GLY", topology.addChain(chain_id))
        topology.addAtom("O", app.element.oxygen, residue)
        system.addParticle(16.0)
        nonbonded.addParticle(charge, 0.3, 0.0)
    system.addForce(nonbonded)
    return system, topology, np.array([[0., 0., 0.], [4., 0., 0.]])


def test_openmm_keeps_stepping_with_other_reporters_while_worker_is_busy(tmp_path):
    import openmm as mm
    from openmm import app

    system, topology, coords = _two_atom_system()
    sim = app.Simulation(topology, system, mm.VerletIntegrator(0.001),
                         mm.Platform.getPlatformByName("Reference"))
    sim.context.setPositions(unit.Quantity(coords, unit.angstrom))

    class FrequentReporter:
        def __init__(self):
            self.steps = []

        def describeNextReport(self, simulation):
            return (2 - simulation.currentStep % 2, True, False, False, False, False)

        def report(self, simulation, state):
            self.steps.append(simulation.currentStep)

    gate, marker = tmp_path / "gate", tmp_path / "started"
    frequent = FrequentReporter()
    # fake 的 ref_extent=2;这里给平移成 2 Å 的参考
    sim.context.setPositions(unit.Quantity(coords / 2, unit.angstrom))
    rep = ObserverReporter(
        MANIFEST, make_instance(tmp_path, {"gate": str(gate), "started": str(marker)},
                                interval_steps=3, indices=[0, 1]))
    sim.reporters.extend([frequent, rep])
    try:
        sim.step(6)  # 分析被门控住时必须已经返回
        wait_started(marker)
        assert sim.currentStep == 6 and frequent.steps == [2, 4, 6]
        assert rep.n_submitted == 2 and rep.n_reports == 0
    finally:
        gate.touch()
        rep.close(timeout=20)
    assert rep.n_reports == 2 and rep.latest_result["step"] == 6
    assert rep.latest_result["time_ps"] == pytest.approx(0.006)


# --- POC 特有:单位换算(nm manifest) -------------------------------------


def test_unit_conversion_to_nm(tmp_path):
    import copy
    m = copy.deepcopy(MANIFEST)
    m["inputs"]["snapshot"]["units"]["length"] = "nm"
    with ObserverReporter(m, make_instance(tmp_path)) as rep:
        rep.report(SimpleNamespace(currentStep=500),
                   State(np.array([[0., 0., 0.], [20., 0., 0.]])))  # Å
    # 假分析器对收到的坐标求和;manifest 要 nm → 20 Å = 2 nm
    assert rep.latest_result["e_coul_rl"] == pytest.approx(2.0)


# --- 验收后修复(2026-11-15,Claude;docs/ACCEPTANCE_2026-11-15_JAXPBSA_OBSERVER_POC.md) ---


def test_jax_framework_forces_preallocation_off(monkeypatch):
    """P4:framework=jax 时 runtime 强制关 JAX 预分配,manifest 不写 env_before_start、甚至写 true 也不行。"""
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
    assert _worker_environment({}, 1, framework="jax")["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    env = _worker_environment({"XLA_PYTHON_CLIENT_PREALLOCATE": "true"}, 1, framework="jax")
    assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    # 非 jax 框架不替用户改
    assert _worker_environment({}, 1, framework="none")["XLA_PYTHON_CLIENT_PREALLOCATE"] == "true"


def test_pythonpath_keeps_sys_path_order():
    """P13:父进程 sys.path 原序在前(sys.path[0] 仍是第一个),本包根追加在后。"""
    import os
    import sys
    from molink.observer import reporter as runtime
    parts = _worker_environment({}, 1)["PYTHONPATH"].split(os.pathsep)
    assert parts[0] == os.path.abspath(sys.path[0] or os.curdir)
    assert str(runtime._PACKAGE_ROOT) in parts


def test_first_flagged_frame_is_printed(tmp_path, capsys):
    """P7:flag 模式下第一帧被 flag 时打印一次(原版 online.py:483-487)。"""
    with ObserverReporter(MANIFEST, make_instance(tmp_path, {"failure": "margin"})) as rep:
        for step in (500, 1000):
            rep.report(SimpleNamespace(currentStep=step),
                       State(np.array([[0., 0., 0.], [2., 0., 0.]])))
            deadline = time.monotonic() + 10
            while rep.n_reports < step // 500:
                rep.poll()
                assert time.monotonic() < deadline
                time.sleep(0.01)
    out = capsys.readouterr().out
    assert out.count("首个被 flag 的帧") == 1 and "step 500" in out
    assert rep.n_flagged == 2


def test_worker_gives_writable_coordinates(tmp_path):
    """B5:worker 交给分析器的是可写数组(原版经 pickle 收到可写数组)。"""
    with ObserverReporter(MANIFEST, make_instance(tmp_path, {"inplace": True})) as rep:
        rep.report(SimpleNamespace(currentStep=500),
                   State(np.array([[0., 0., 0.], [2., 0., 0.]])))
    assert rep.latest_result["e_coul_rl"] == pytest.approx(2.0)
