"""Hamiltonian 归约层的配置侧(docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md);插件的数值验收在 experiments/2026-12-22_reduction。"""
import copy

import numpy as np
import pytest

from molink.compose import graph
from molink.forces import hamiltonian
from molink.forces.entries import module_graph

LIBS = {"jax": "/j.so", "pjrt": "/p.so", "edge_builder": "/e.so"}


def _models(weights=(None, None), observe=(False, False), form="shared_vec"):
    meta = {"form": form, "rcut_nm": 0.5, "pair_capacity": 10, "n_atoms": 4, "periodic": True}
    return [{"id": k, "variants": {form: {"dir": f"/{k}", "meta": meta}}, "globals": None, "weight": w, "observe_only": o}
            for k, w, o in zip("ab", weights, observe)]


def _problems(inst, monkeypatch):
    monkeypatch.setattr("molink.jaxmlp.force.read_meta", lambda d: _models()[0]["variants"]["shared_vec"]["meta"])
    return graph.contract_problems(inst, 4, True)


def test_unweighted_graph_is_unchanged():
    g = graph.build(_models(), "vectors", False, LIBS)
    assert len(g["modules"]) == 4 and "statistics" not in g
    assert g["modules"][3]["config"] == {"role": "backward", "capacity": 10, "edges": "edges", "count": "ecount", "grads": ["gvec_0", "gvec_1"]}
    assert not any(k in m for m in g["modules"] for k in ("weight", "observe_only", "globals"))


def test_weights_reach_the_backward_module(monkeypatch):
    lam = {"parameter": "lam", "default": 0.25, "scale": 2.0}
    g = graph.build(_models((0.5, lam)), "vectors", False, LIBS, statistics="s")
    b = g["modules"][3]
    assert b["config"]["grad_weights"] == [0.5, 2.0] and b["config"]["grad_weight_globals"] == [-1, 0] and b["globals"] == {"lam": 0.25}
    assert g["statistics"] == [{"name": "s", "terms": [[1, 4], [2, 5]]}]   # 每个模型 + 它自己的反向实例
    assert all(g["modules"][k]["observe_only"] and "grad_weights" not in g["modules"][k]["config"] for k in (4, 5))
    assert _problems(g, monkeypatch) == []
    module_graph.parse(g, 4)
    for change in ({"grad_weights": [1.0, 2.0]}, {"grad_weight_globals": [-1, -1]}):
        bad = copy.deepcopy(g)
        bad["modules"][3]["config"].update(change)
        assert any("reduces it with weight" in p for p in _problems(bad, monkeypatch))
    bad = copy.deepcopy(g)
    bad["modules"][3]["weight"] = 2.0
    assert any("weight of its own" in p for p in _problems(bad, monkeypatch))
    bad = copy.deepcopy(g)
    del bad["modules"][3]   # 驱动路径没有汇总:只观测的汇总不算数
    assert any("exactly once" in p for p in _problems(bad, monkeypatch))


def test_observed_model_does_not_drive(monkeypatch):
    g = graph.build(_models(observe=(False, True)), "vectors", False, LIBS)
    assert g["modules"][3]["config"]["grads"] == ["gvec_0"] and g["modules"][2]["observe_only"] and g["modules"][4]["observe_only"]
    assert _problems(g, monkeypatch) == []


@pytest.mark.parametrize("w", ["1", True, float("nan"), {"parameter": "x"}, {"parameter": "", "default": 1}, {"parameter": "x", "default": 1, "y": 2}])
def test_bad_weights(w):
    with pytest.raises(ValueError, match="weight must be"):
        module_graph.parse({"modules": [{"library": "/a.so", "weight": w}]}, 4)


def test_parse_statistics_and_parameter_defaults():
    m = {"library": "/a.so"}
    with pytest.raises(ValueError, match="module indices"):
        module_graph.parse({"modules": [m, m], "statistics": [{"name": "s", "terms": [[0], [2]]}]}, 4)
    w = lambda d: {**m, "weight": {"parameter": "lam", "default": d}}  # noqa: E731
    with pytest.raises(ValueError, match="two defaults"):
        module_graph.parse({"modules": [w(0.1), w(0.2)]}, 4)
    assert module_graph.parse({"modules": [w(0.1), w(0.1)]}, 4)["modules"][1]["weight"] == (1.0, "lam", 0.1)


def test_energy_matrix():
    W = np.array([[1, 0, 0], [0.5, -1, 0]], float)
    assert np.allclose(hamiltonian.energy_matrix([2.0, 3.0, np.nan], W), [2.0, -2.0])
    assert hamiltonian.energy_matrix(np.ones((5, 3)), W).shape == (5, 2)
    with pytest.raises(ValueError, match="one column per module"):
        hamiltonian.energy_matrix([1.0, 2.0], W)


def test_energy_matrix_nan_stays_in_its_own_hamiltonian():
    U = hamiltonian.energy_matrix([3.0, np.nan], [[1, 0], [0, 1]])
    assert U[0] == 3.0 and np.isnan(U[1])
    U = hamiltonian.energy_matrix([[3.0, np.inf], [np.nan, 2.0]], [[1, 0], [0, 2], [0, 0]])
    assert U[0, 0] == 3.0 and U[0, 1] == np.inf and np.isnan(U[1, 0]) and U[1, 1] == 4.0 and list(U[:, 2]) == [0.0, 0.0]


class _Force:
    """只有 parameter_derivative 用到的接口。模块:(权重, 权重参数, 自己的全局参数, 只观测, config)。"""

    def __init__(self, *mods):
        self.m = mods

    getNumModules = lambda self: len(self.m)  # noqa: E731
    getModuleWeight = lambda self, m: self.m[m][0]  # noqa: E731
    getModuleWeightParameter = lambda self, m: self.m[m][1]  # noqa: E731
    getNumGlobalParameters = lambda self, m: len(self.m[m][2])  # noqa: E731
    getGlobalParameterName = lambda self, i, m: self.m[m][2][i]  # noqa: E731
    getModuleObserveOnly = lambda self, m: self.m[m][3]  # noqa: E731
    getModuleConfig = lambda self, m: self.m[m][4]  # noqa: E731


def test_parameter_derivative():
    d = hamiltonian.parameter_derivative
    back = (1.0, "", ["lam"], False, '{"grad_weight_globals": [0]}')
    f = _Force((2.0, "lam", [], False, "{}"), (1.0, "", ["mu"], False, "{}"), back)
    assert d(f, [3.0, 5.0, 0.0], "lam") == 6.0
    # U = λ·E(λ):还差 λ·dE/dλ,算不出就报错,不给少一项的值
    for own in ((1.0, "lam", ["lam"], False, "{}"), (1.0, "", ["lam"], False, "{}")):
        with pytest.raises(ValueError, match="parameter of module 1 itself"):
            d(_Force((2.0, "lam", [], False, "{}"), own), [3.0, 5.0], "lam")
    # 只观测的模块不进合力,它自己的 λ 与能量都不影响;常数权重 0 的模块能量可以是 inf
    f = _Force((2.0, "lam", [], False, "{}"), (1.0, "", ["lam"], True, "{}"), (0.0, "lam", [], False, "{}"))
    assert d(f, [3.0, np.nan, np.inf], "lam") == 6.0
    with pytest.raises(ValueError, match="no module weight"):
        d(f, [3.0, 1.0, 1.0], "nu")
