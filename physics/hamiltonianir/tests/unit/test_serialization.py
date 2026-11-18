"""#007: normalization + content hash. Deterministic permutation tests."""

from __future__ import annotations

import itertools

from hamiltonianir.hir import parse_doc
from hamiltonianir.serialization import content_hash, normalize_doc


def small_doc() -> dict:
    return {
        "schema_version": "0.1",
        "name": "hash_test",
        "particles": [
            {"id": "B", "species": "Y", "mass": [12.0, "u"],
             "charge": [0.0, "e"]},
            {"id": "A", "species": "X", "mass": [10.0, "u"],
             "charge": [0.5, "e"]},
        ],
        "parameters": [
            {"name": "r0", "value": [0.2, "nm"]},
            {"name": "k", "value": [1000.0, "kJ/mol/nm**2"]},
        ],
        "topology": {"bonds": [{"a": "B", "b": "A"}]},
        "boundary": {"type": "vacuum"},
        "energy_terms": [
            {"name": "bond", "operator": "harmonic_bond",
             "selection": {"kind": "pair_list", "pairs": [["B", "A"]]},
             "parameter_refs": ["k", "r0"]},
        ],
    }


def test_permutation_invariance():
    """Reordering particles / parameters / terms / pairs keeps the hash."""
    base = parse_doc(small_doc())
    h0 = content_hash(base)
    for p_perm, q_perm in itertools.product(
            itertools.permutations(range(2)), repeat=2):
        raw = small_doc()
        raw["particles"] = [raw["particles"][i] for i in p_perm]
        raw["parameters"] = [raw["parameters"][i] for i in q_perm]
        raw["topology"]["bonds"] = [{"a": "A", "b": "B"}]  # mirrored pair
        assert content_hash(parse_doc(raw)) == h0


def test_semantic_change_changes_hash():
    base = parse_doc(small_doc())
    h0 = content_hash(base)

    changed = small_doc()
    changed["parameters"][0]["value"] = [0.25, "nm"]  # r0 value
    assert content_hash(parse_doc(changed)) != h0

    changed = small_doc()
    changed["parameters"][1] = {"name": "k", "value": [2000.0, "kJ/mol/nm**2"]}
    assert content_hash(parse_doc(changed)) != h0

    changed = small_doc()
    changed["particles"][1]["charge"] = [0.6, "e"]
    assert content_hash(parse_doc(changed)) != h0


def test_unit_spelling_with_same_dimension_changes_hash():
    """0.2 nm vs 2.0 angstrom are the same physics BUT the serialized IR
    keeps the original unit spelling in M0 — so hashes differ. Documented
    behavior: normalize units before comparing, or hash the canonical dump."""
    base = parse_doc(small_doc())
    changed = small_doc()
    changed["parameters"][0] = {"name": "r0", "value": [2.0, "angstrom"]}
    assert content_hash(parse_doc(changed)) != content_hash(base)


def test_normalize_sorts_lists():
    doc = parse_doc(small_doc())
    norm = normalize_doc(doc)
    assert [p.id for p in norm.particles] == ["A", "B"]
    assert [p.name for p in norm.parameters] == ["k", "r0"]
    assert norm.topology.bonds[0].a == "A"
    assert norm.topology.bonds[0].b == "B"


def test_hash_stable_across_calls():
    doc = parse_doc(small_doc())
    assert content_hash(doc) == content_hash(doc)
