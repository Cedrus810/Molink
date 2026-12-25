"""显存检查(2026-12-22,F5)。"""
import pytest

from molink.runtime import memory as M

MEM = {"total_mb": 11264.0, "free_mb": 6000.0, "process_mb": None}


def test_check():
    ok = M.check({"expected_mb": 1400, "replicas": 4, "min_free_mb": 400}, memory=MEM)
    assert ok["ok"] and ok["need_mb"] == 6000 and "4 x 1400 + 400" in ok["message"]
    short = {"expected_mb": 1500, "replicas": 4, "min_free_mb": 1}
    assert M.check(short, memory=MEM)["ok"] is False
    with pytest.raises(MemoryError, match="6000 MB free of 11264, needed 6001"):
        M.check({**short, "on_shortage": "refuse"}, memory=MEM)
    assert M.check({}, memory=MEM)["ok"]          # 没给数就不判


def test_parse_errors():
    for bad, needle in (({"mode": "x"}, "keys"), ({"replicas": 0}, "replicas"), ({"expected_mb": -1}, "expected_mb"),
                        ({"on_shortage": "stop"}, "on_shortage")):
        with pytest.raises(ValueError, match=needle):
            M.parse(bad)


def test_no_gpu_means_not_checked(monkeypatch):
    monkeypatch.setattr(M, "device_memory", lambda device=0: None)
    assert M.check({"expected_mb": 10, "on_shortage": "refuse"})["ok"] is None


def test_reads_this_machine():
    m = M.device_memory(0)
    if m is None:
        pytest.skip("no GPU")
    assert 0 < m["free_mb"] <= m["total_mb"]
