"""#008 acceptance: injected defects are detected, localized, and the
clean system produces no false positives."""

from __future__ import annotations

import numpy as np
import pytest

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.errors import HIRError
from hamiltonianir.hir import PhysicalSystem, parse_doc
from hamiltonianir.validation import build_report, run_checks
from hamiltonianir.validation.inject import (
    SignFlipInterpreter,
    inject_unit_defect,
    parse_injection,
)
from tests.helpers import build_case


@pytest.fixture(scope="module")
def case():
    doc, positions, lambdas = build_case(n=4, seed=42, periodic=True,
                                         with_lambda=True)
    system = PhysicalSystem.from_doc(parse_doc(doc))
    return doc, system, positions, lambdas


def outcomes_dict(outcomes):
    return {o.rule: o for o in outcomes}


def test_clean_system_all_pass(case):
    doc, system, positions, lambdas = case
    outcomes = run_checks(system, positions, lambdas)
    by_rule = outcomes_dict(outcomes)
    for rule, o in by_rule.items():
        assert o.status == "pass", (rule, o.message)
    report = build_report(parse_doc(doc), outcomes)
    assert report["status"] == "pass"
    assert len(report["checks"]) == 5


def test_defect_A_sign_flip_detected_and_localized(case):
    doc, system, positions, lambdas = case
    wrapped = SignFlipInterpreter(
        NumPyReferenceInterpreter(system), flipped_term="bonds")
    outcomes = run_checks(system, positions, lambdas, interpreter=wrapped)
    o = outcomes_dict(outcomes)["force_gradient_consistency"]
    assert o.status == "fail"
    # localization: exactly the flipped term and the total fail
    assert set(o.metrics["failing"]) == {"bonds", "__total__"}
    assert o.metrics["failing"]["bonds"] == pytest.approx(
        o.metrics["residuals"]["bonds"])
    assert "lj" not in o.metrics["failing"]


def test_defect_B_wrong_unit_dimension_detected(case):
    doc, system, positions, lambdas = case
    broken = inject_unit_defect(system, "bond_k", "kJ/mol")
    outcomes = run_checks(broken, positions, lambdas)
    by_rule = outcomes_dict(outcomes)
    o = by_rule["units_consistency"]
    assert o.status == "fail"
    assert "bonds" in o.metrics["failing_terms"]
    assert o.metrics["errors"]["bonds"]["code"] == "HI-UNT-001"
    # physical rules must not silently run on an unbindable system
    assert by_rule["force_gradient_consistency"].status == "not_applicable"


def test_defect_C_dangling_reference_rejected_at_load():
    doc, _, _ = build_case(n=3, seed=7)
    doc["energy_terms"][0]["parameter_refs"] = ["bond_k", "ghost"]
    with pytest.raises(HIRError) as ei:
        parse_doc(doc)
    assert ei.value.code == "HI-REF-001"


def test_detection_summary_three_classes(case):
    """M0 acceptance: 3/3 defect classes detected, clean run passes."""
    doc, system, positions, lambdas = case
    results = {}

    clean = run_checks(system, positions, lambdas)
    results["clean"] = all(o.status == "pass" for o in clean)

    wrapped = SignFlipInterpreter(NumPyReferenceInterpreter(system), "lj")
    results["sign_flip"] = any(
        o.status == "fail" and "lj" in o.metrics.get("failing", {})
        for o in run_checks(system, positions, lambdas,
                            interpreter=wrapped))

    broken = inject_unit_defect(system, "lj_e_on", "nm")
    results["unit_dim"] = any(
        o.status == "fail" for o in run_checks(broken, positions, lambdas))

    assert results == {"clean": True, "sign_flip": True,
                       "unit_dim": True}


def test_parse_injection_spec():
    assert parse_injection("sign_flip:bonds") == ("sign_flip", "bonds")
    assert parse_injection("unit_dim:bond_k=kJ/mol") == (
        "unit_dim", "bond_k", "kJ/mol")
    with pytest.raises(HIRError):
        parse_injection("nonsense")
    with pytest.raises(HIRError):
        parse_injection("sign_flip:")
