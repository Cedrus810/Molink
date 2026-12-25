"""module_graph 入口(2026-12-16;docs/MODULE_DATAFLOW_DESIGN.md,P3.1 / P3.2):清单校验、实例解析(不用 GPU)。
图的合法性与数值在 MOLINKForce 里,验收见 experiments/2026-12-16_module_dataflow(180,2080 Ti)。"""
import os

import pytest
import yaml

from molink.forces.entries import module_graph as mg

MANIFEST = os.path.join(os.path.dirname(__file__), "..", "molink", "forces", "manifests", "module_graph.yaml")


def _inst():
    return {"shared_buffers": [{"name": "geom_r", "dtype": "float32", "count": {"per_atom": 4}}],
            "modules": [{"library": "/x/lib.so", "config": {"role": "harm", "buffer": "geom_r", "k": 50.0},
                         "inputs": ["geom_r"]},
                        {"library": "/x/lib.so", "config": '{"role": "geom", "buffer": "geom_r"}', "outputs": ["geom_r"],
                         "produces_forces": False, "globals": {"s": 1.0}}]}


def test_manifest_valid():
    from molink.manifest import validate_manifest
    m = yaml.safe_load(open(MANIFEST))
    res = validate_manifest(m, subject="module_graph")
    assert res.ok, res.summary()
    assert m["adapter"]["options"]["builder"] == "molink.forces.entries.module_graph:build"


def test_parse():
    g = mg.parse(_inst(), 64)
    assert g["shared"] == [("geom_r", "float32", 256)]
    m0, m1 = g["modules"]
    assert m0["config"] == {"role": "harm", "buffer": "geom_r", "k": 50.0} and m0["inputs"] == ["geom_r"]
    assert m1["config"] == {"role": "geom", "buffer": "geom_r"}
    assert m0["produces_forces"] and not m1["produces_forces"] and m1["globals"] == {"s": 1.0}


@pytest.mark.parametrize("bad, needle", [
    ({"modules": []}, "non-empty"),
    ({"modules": [{"config": {}}]}, "library"),
    ({"modules": [{"library": "/x.so", "outputs": [], "extra": 1}]}, "unknown keys"),
    ({"modules": [{"library": "/x.so"}], "shared_buffers": [{"name": "b", "dtype": "float16", "count": 4}]}, "dtype"),
    ({"modules": [{"library": "/x.so"}], "shared_buffers": [{"name": "b", "dtype": "float32", "count": 0}]}, "count"),
    ({"modules": [{"library": "/x.so"}], "shared_buffers": [{"name": "b", "dtype": "float32", "count": {"per_atom": 0}}]},
     "count"),
    ({"modules": [{"library": "/x.so"}], "concurrent": True}, "unknown instance keys"),      # 拼错的键不能被悄悄忽略
    ({"modules": [{"library": "/x.so"}], "concurrent_modules": "yes"}, "true or false"),
    ({"modules": [{"library": "/x.so", "config": "not json"}]}, "not JSON"),
    ({"modules": [{"library": "/x.so", "neighbor_lists": [{"name": "nl", "group_a": "all"}]}]}, "d_max"),
    ({"modules": [{"library": "/x.so", "neighbor_lists": [{"name": "nl", "group_a": "some", "d_max": 0.5}]}]}, "group_a"),
])
def test_parse_rejects(bad, needle):
    with pytest.raises(ValueError, match=needle):
        mg.parse(bad, 8)


def test_parse_per_particle_and_tables(tmp_path):
    import numpy as np
    q, t = np.arange(8.0).reshape(4, 2), np.arange(6.0).reshape(2, 3)
    np.save(tmp_path / "t.npy", t)
    m = {"library": "/x.so", "per_particle": {"names": ["q", "r"], "values": q.tolist()}, "tables": [{"name": "a", "values": str(tmp_path / "t.npy")}, {"name": "b", "values": [1, 2]}]}
    got = mg.parse({"modules": [m]}, 4)["modules"][0]
    assert got["per_particle"][0] == ["q", "r"] and np.array_equal(got["per_particle"][1], q)
    assert [n for n, _a in got["tables"]] == ["a", "b"] and np.array_equal(got["tables"][0][1], t) and got["tables"][1][1].shape == (2,)
    plain = mg.parse({"modules": [{"library": "/x.so"}]}, 4)["modules"][0]
    assert plain["per_particle"] is None and plain["tables"] == []
    for change, needle in (({"per_particle": {"names": ["q"], "values": q.tolist()}}, "4 atoms x 1 parameters"),
                           ({"per_particle": {"names": ["q", "q"], "values": q.tolist()}}, "different names"),
                           ({"tables": [{"name": "a", "values": [[1, 2], [3]]}]}, "rectangular"),
                           ({"tables": [{"name": "a", "values": [1, float("nan")]}]}, "finite"),
                           ({"tables": [{"name": "a", "values": "/no/such.npy"}]}, "npy"),
                           ({"tables": [{"name": "a", "values": [1]}] * 2}, "its own name")):
        with pytest.raises(ValueError, match=needle):
            mg.parse({"modules": [{**m, **change}]}, 4)


def test_parse_neighbor_lists():
    inst = {"modules": [{"library": "/x.so", "neighbor_lists": [{"name": "nl", "group_a": "all", "d_max": 0.5, "capacity": 100},
                                                                {"name": "ab", "group_a": [0, 1], "group_b": [2], "d_max": 0.3}]}],
            "concurrent_modules": True}
    lists = mg.parse(inst, 4)["modules"][0]["neighbor_lists"]
    assert lists[0] == {"name": "nl", "a": [0, 1, 2, 3], "b": [], "d_max": 0.5, "capacity": 100}
    assert lists[1]["a"] == [0, 1] and lists[1]["b"] == [2]


def test_build_registers_modules_without_assert():
    """addModule 不能放在 assert 里(复核 2026-12-16:PYTHONOPTIMIZE=1 时模块 1 没注册,"module index 1 out of range")。"""
    import ast
    src = open(mg.__file__).read()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assert):
            assert "addModule" not in ast.unparse(node), ast.unparse(node)

