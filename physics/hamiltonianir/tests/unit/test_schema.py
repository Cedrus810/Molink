import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from hamiltonianir.errors import (
    DanglingReferenceError,
    HIRError,
    SchemaError,
    SemanticsError,
    UnsupportedFeatureError,
)
from hamiltonianir.hir import doc_from_json, doc_from_yaml, parse_doc

ROOT = Path(__file__).resolve().parents[2]


def base_doc() -> dict:
    """Minimal valid document: harmonic-bonded diatomic + LJ/Coulomb."""
    return {
        "schema_version": "0.1",
        "name": "test_system",
        "particles": [
            {"id": "A", "species": "X", "mass": [10.0, "u"], "charge": [0.5, "e"]},
            {"id": "B", "species": "Y", "mass": [12.0, "u"], "charge": [-0.5, "e"]},
        ],
        "parameters": [
            {"name": "bond_k", "value": [1000.0, "kJ/mol/nm**2"]},
            {"name": "bond_r0", "value": [0.15, "nm"]},
            {"name": "lj_s", "value": [0.3, "nm"]},
            {"name": "lj_e", "value": [0.1, "kJ/mol"]},
        ],
        "topology": {"bonds": [{"a": "A", "b": "B"}]},
        "boundary": {"type": "vacuum"},
        "energy_terms": [
            {"name": "bond", "operator": "harmonic_bond",
             "selection": {"kind": "topology_bonds"},
             "parameter_refs": ["bond_k", "bond_r0"]},
            {"name": "lj", "operator": "lennard_jones",
             "selection": {"kind": "all_pairs", "exclude": [["A", "B"]]},
             "parameter_refs": ["lj_s", "lj_e"]},
        ],
        "semantics": {"periodicity": "vacuum"},
    }


def test_valid_document_parses():
    doc = parse_doc(base_doc())
    assert doc.name == "test_system"
    assert len(doc.energy_terms) == 2


def test_yaml_and_json_roundtrip(tmp_path):
    doc = parse_doc(base_doc())
    as_json = doc.model_dump_json(indent=2)
    again = doc_from_json(as_json)
    assert again == doc
    assert again.model_dump(mode="json") == doc.model_dump(mode="json")

    p = tmp_path / "sys.yaml"
    p.write_text(json.dumps(base_doc()))  # JSON is valid YAML
    assert doc_from_yaml(p.read_text()) == doc


def test_unsupported_schema_version():
    bad = base_doc() | {"schema_version": "9.9"}
    with pytest.raises(SchemaError) as ei:
        parse_doc(bad)
    assert ei.value.code == "HI-SCH-002"


def test_structural_failure_wrapped():
    bad = base_doc() | {"unknown_field": 1}
    with pytest.raises(SchemaError) as ei:
        parse_doc(bad)
    assert ei.value.code == "HI-SCH-001"


def test_no_particles():
    bad = base_doc() | {"particles": []}
    with pytest.raises(HIRError) as ei:
        parse_doc(bad)
    assert ei.value.code == "HI-SCH-003"


def test_duplicate_particle_id():
    bad = base_doc()
    bad["particles"][1] = bad["particles"][0].model_dump() if hasattr(
        bad["particles"][0], "model_dump") else dict(bad["particles"][1])
    bad["particles"] = [dict(bad["particles"][0]), dict(bad["particles"][0])]
    with pytest.raises(DanglingReferenceError) as ei:
        parse_doc(bad)
    assert ei.value.code == "HI-REF-002"


def test_dangling_bond_reference():
    bad = base_doc()
    bad["topology"] = {"bonds": [{"a": "A", "b": "ZZZ"}]}
    with pytest.raises(DanglingReferenceError) as ei:
        parse_doc(bad)
    assert ei.value.code == "HI-REF-003"


def test_self_pair_rejected():
    bad = base_doc()
    bad["topology"] = {"bonds": [{"a": "A", "b": "A"}]}
    with pytest.raises(DanglingReferenceError) as ei:
        parse_doc(bad)
    assert ei.value.code == "HI-REF-004"


def test_dangling_parameter_reference():
    bad = base_doc()
    bad["energy_terms"][0]["parameter_refs"] = ["bond_k", "nope"]
    with pytest.raises(DanglingReferenceError) as ei:
        parse_doc(bad)
    assert ei.value.code == "HI-REF-001"


def test_dangling_selection_reference():
    bad = base_doc()
    bad["energy_terms"][1]["selection"] = {
        "kind": "all_pairs", "exclude": [["A", "QQQ"]]}
    with pytest.raises(DanglingReferenceError) as ei:
        parse_doc(bad)
    assert ei.value.code == "HI-REF-003"


def test_unknown_operator_rejected():
    bad = base_doc()
    bad["energy_terms"][0]["operator"] = "morse"
    with pytest.raises(UnsupportedFeatureError) as ei:
        parse_doc(bad)
    assert ei.value.code == "HI-CAP-001"


def test_vacuum_with_box_conflict():
    bad = base_doc()
    bad["boundary"] = {"type": "vacuum",
                       "box_lengths": [[2.0, "nm"], [2.0, "nm"], [2.0, "nm"]]}
    with pytest.raises(SemanticsError) as ei:
        parse_doc(bad)
    assert ei.value.code == "HI-SEM-001"


def test_periodic_needs_box():
    bad = base_doc()
    bad["boundary"] = {"type": "periodic"}
    bad["semantics"] = {"periodicity": "orthorhombic_min_image"}
    with pytest.raises(SemanticsError) as ei:
        parse_doc(bad)
    assert ei.value.code == "HI-SEM-001"


def test_nonpositive_box_rejected():
    bad = base_doc()
    bad["boundary"] = {"type": "periodic",
                       "box_lengths": [[2.0, "nm"], [0.0, "nm"], [2.0, "nm"]]}
    bad["semantics"] = {"periodicity": "orthorhombic_min_image"}
    with pytest.raises(SemanticsError) as ei:
        parse_doc(bad)
    assert ei.value.code == "HI-SEM-002"


def test_bad_particle_mass_dimension():
    bad = base_doc()
    bad["particles"][0]["mass"] = [10.0, "nm"]
    with pytest.raises(HIRError) as ei:
        parse_doc(bad)
    assert ei.value.code == "HI-UNT-001"


def test_lambda_scaling_flow():
    doc = base_doc()
    doc["parameters"].append({"name": "lj_e_off", "value": [0.0, "kJ/mol"]})
    doc["energy_terms"][1] = {
        "name": "lj", "operator": "lennard_jones",
        "selection": {"kind": "all_pairs", "exclude": [["A", "B"]]},
        "lambda_scaling": {"lambda_name": "q",
                           "endpoints_a": ["lj_s", "lj_e_off"],
                           "endpoints_b": ["lj_s", "lj_e"]},
    }
    doc["lambda_parameters"] = [{"name": "q"}]
    parsed = parse_doc(doc)
    assert parsed.energy_terms[1].lambda_scaling is not None

    # unknown lambda name
    doc["lambda_parameters"] = []
    with pytest.raises(DanglingReferenceError) as ei:
        parse_doc(doc)
    assert ei.value.code == "HI-REF-007"

    # lambda range lock
    doc["lambda_parameters"] = [{"name": "q", "lower": 0.2, "upper": 1.0}]
    with pytest.raises(UnsupportedFeatureError) as ei:
        parse_doc(doc)
    assert ei.value.code == "HI-CAP-002"


def test_term_binding_mode_exclusive():
    bad = base_doc()
    t = bad["energy_terms"][0]
    bad["energy_terms"][0] = t | {"lambda_scaling": {
        "lambda_name": "q", "endpoints_a": ["bond_k"],
        "endpoints_b": ["bond_r0"]}}
    bad["lambda_parameters"] = [{"name": "q"}]
    with pytest.raises(SemanticsError) as ei:
        parse_doc(bad)
    assert ei.value.code == "HI-SEM-001"


def test_schema_export_in_sync():
    """schemas/physical-ir-v0.json must equal the model export byte-for-byte."""
    schema_path = ROOT / "schemas" / "physical-ir-v0.json"
    assert schema_path.exists(), "run scripts/export_schema.py"
    from hamiltonianir.hir.schema import PhysicalSystemDoc
    expected = json.dumps(PhysicalSystemDoc.model_json_schema(),
                          indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    assert schema_path.read_text(encoding="utf-8") == expected


def test_validation_error_not_leaked_raw():
    """pydantic failures must surface as HIRError subclasses, not raw."""
    bad = base_doc()
    bad["particles"][0]["mass"] = "not-a-pair"
    with pytest.raises(HIRError):
        parse_doc(bad)
