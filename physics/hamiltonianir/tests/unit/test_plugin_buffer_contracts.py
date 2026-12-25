"""Static shared-buffer contract comparison (plugins/buffer_contracts.py, 2026-12-22)."""
import copy

import pytest

from hamiltonianir.plugins import check_buffer_contracts

EDGES = {"kind": "molink.edges/1", "rcut_nm": 0.5, "periodic": True, "n_atoms": 10, "capacity": 100, "edge_set": "e"}
GRAD = {"kind": "molink.edge_vectors.grad/1", "reduce": "once", "capacity": 100, "edge_set": "e"}


def _graph():
    return [{"name": "producer", "inputs": [], "outputs": ["e"], "contracts": {"e": {**EDGES, "superset_allowed": True}}},
            {"name": "model", "inputs": ["e"], "outputs": ["g"], "contracts": {"e": dict(EDGES), "g": dict(GRAD)}},
            {"name": "reducer", "inputs": ["e", "g"], "outputs": [], "contracts": {"g": dict(GRAD)}}]


def test_consistent_graph_has_no_findings():
    assert check_buffer_contracts(_graph()) == []


@pytest.mark.parametrize("key,value", [("rcut_nm", 0.4), ("periodic", False), ("n_atoms", 11), ("capacity", 99), ("edge_set", "e2")])
def test_each_conflicting_field_is_named(key, value):
    g = _graph()
    g[1]["contracts"]["e"][key] = value
    (f,) = check_buffer_contracts(g)
    assert (f.stage, f.status, f.metrics["buffer"], f.metrics["field"]) == ("static", "fail", "e", key)
    assert f"requires {key} = {value}" in f.message and f"gives {EDGES[key]}" in f.message


def test_superset_cutoff_needs_both_sides():
    g = _graph()
    g[1]["contracts"]["e"]["rcut_nm"] = 0.4
    assert len(check_buffer_contracts(g)) == 1
    g[1]["contracts"]["e"]["accepts_superset_rcut"] = True
    assert check_buffer_contracts(g) == []
    smaller = copy.deepcopy(g)
    smaller[1]["contracts"]["e"]["rcut_nm"] = 0.6
    assert len(check_buffer_contracts(smaller)) == 1
    del g[0]["contracts"]["e"]["superset_allowed"]
    assert len(check_buffer_contracts(g)) == 1


def test_gradient_is_reduced_exactly_once():
    g = _graph()
    assert "reduced by 0 modules" in check_buffer_contracts(g[:2])[0].message
    assert "reduced by 2 modules" in check_buffer_contracts(g + [{**g[2], "name": "again"}])[0].message
    # a reader that does not state the key (analysis only) is not counted
    assert check_buffer_contracts(g + [{"name": "reader", "inputs": ["g"], "outputs": [], "contracts": {}}]) == []


def test_missing_producer_contract_and_double_producer():
    g = _graph()
    g[0]["contracts"] = {}
    assert "declares no contract" in check_buffer_contracts(g)[0].message
    assert "has no producer" in check_buffer_contracts(_graph()[1:])[0].message
    assert "two producers" in check_buffer_contracts(_graph() + [{"name": "p2", "inputs": [], "outputs": ["e"], "contracts": {}}])[0].message
