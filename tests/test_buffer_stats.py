"""molink.forces.buffer_stats:配置与状态解码(docs/DESIGN_2026-12-23_BUFFER_STATS.md)。模块本身要 GPU,不在这里。"""
import json

import numpy as np

from molink.forces import buffer_stats
from molink.forces.entries import module_graph


def _moments(x):
    return [len(x), x.sum(), (x ** 2).sum(), x.min(), x.max(), 0]


def _state(done, last, have, bins=4, lo=0.0, hi=2.0):
    """按 buffer_stats.cu 的 save_state 写的布局;done、last:序列 × 数。"""
    key = json.dumps({"name": "r", "series": len(done), "bins": bins, "min": lo, "max": hi}).encode()
    edges = np.linspace(lo, hi, bins + 1)
    hist = np.array([[[(x < lo).sum(), *np.histogram(x[x < hi], edges)[0], (x >= hi).sum()] for x in part] for part in (done, last)], "<u8") if bins else None
    return (np.array([len(key)], "<i8").tobytes() + key + np.array([1, have, 7, 0], "<i8").tobytes()
            + np.array([[_moments(x) for x in part] for part in (done, last)], "<f8").tobytes() + (hist.tobytes() if bins else b"") + bytes(36))


def test_decode_adds_the_last_sample():
    rng = np.random.default_rng(0)
    done, last = rng.uniform(-0.5, 2.5, (2, 50)), rng.uniform(-0.5, 2.5, (2, 9))
    for have in (0, 1):
        x = np.concatenate([done, last], axis=1) if have else done
        r = buffer_stats.decode(_state(done, last, have))
        assert r["name"] == "r" and r["samples"] == 7 + have and list(r["n"]) == [x.shape[1]] * 2
        for k, f in (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)):
            assert np.allclose(r[k], f(x, axis=1), rtol=1e-12)
        assert np.array_equal(r["counts"], [np.histogram(v[v < 2.0], r["edges"])[0] for v in x])
        assert np.array_equal(r["below"], (x < 0).sum(1)) and np.array_equal(r["above"], (x >= 2).sum(1))
    assert "counts" not in buffer_stats.decode(_state(done, last, 1, bins=0))


def test_module_is_a_valid_observe_only_entry(tmp_path):
    m = buffer_stats.module(str(tmp_path / "s.so"), "evec", "float64", 100, 3, True, "ecount", "edges", {"min": 0, "max": 1, "bins": 10})
    g = module_graph.parse({"shared_buffers": [{"name": "evec", "dtype": "float64", "count": 300}, {"name": "ecount", "dtype": "int32", "count": 2}],
                            "modules": [m]}, 12)["modules"][0]
    assert g["observe_only"] and not g["produces_forces"] and g["inputs"] == ["evec", "ecount"] and g["config"]["edge_set"] == "edges"
