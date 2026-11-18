"""M2: fuzzer campaign regression, delta-debugger reduction, defect suite
acceptance. All budgets kept small (login node)."""

from __future__ import annotations

import numpy as np
import pytest

from hamiltonianir.hir import parse_doc
from hamiltonianir.hir.core import PhysicalSystem
from hamiltonianir.validation import run_checks
from hamiltonianir.validation.fuzzing import (
    fuzz_case,
    run_fuzz_campaign,
)
from hamiltonianir.validation.fuzzing.defects import (
    DEFECT_LIBRARY,
    run_full_defect_suite,
)
from hamiltonianir.validation.reducer import (
    ReductionCase,
    reduced_case_to_json,
    reduce_case,
)


def test_fuzz_campaign_60_seeds_clean():
    """Regression net: 60 seeded systems, zero findings expected. Any
    finding here is either a reference-backend defect or an over-tight
    tolerance — investigate, never silence."""
    s = run_fuzz_campaign(range(60))
    assert s["cases"] == 60
    assert s["findings"] == [], s["findings"]
    assert s["skipped"] == []


def test_fuzz_cases_are_reproducible():
    a_sys, a_pos, a_lam = fuzz_case(123)
    b_sys, b_pos, b_lam = fuzz_case(123)
    assert a_sys == b_sys
    assert np.array_equal(a_pos, b_pos)
    assert a_lam == b_lam


def test_fuzzer_detects_injected_sign_flip():
    """End-to-end: inject a sign flip into a fuzzed system and confirm the
    validation pipeline flags it (fuzzer + rules + injection compose)."""
    system, pos, lambdas = fuzz_case(77)
    terms = [t for t in system.terms if t.name == "bonds"] or \
        [t for t in system.terms]
    target = terms[0].name
    from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
    from hamiltonianir.validation.inject import SignFlipInterpreter
    wrapped = SignFlipInterpreter(NumPyReferenceInterpreter(system),
                                  flipped_term=target)
    outcomes = run_checks(system, pos, lambdas, interpreter=wrapped)
    failing = {o.rule for o in outcomes if o.status == "fail"}
    assert "force_gradient_consistency" in failing


def _failing_case() -> ReductionCase:
    """A 6-particle random system with a sign-flipped bonds term: the
    failure needs only the bonds term, so reduction should shrink it."""
    doc_dict, pos, lambdas = _case_doc()
    return ReductionCase(doc=doc_dict, positions=pos, lambdas=lambdas,
                         inject_defect="sign_flip:bonds",
                         expected_rules=("force_gradient_consistency",))


def _case_doc():
    from tests.helpers import build_case
    return build_case(6, 42, periodic=True, with_lambda=True)


def test_reducer_shrinks_and_preserves_failure():
    case = _failing_case()
    reduced = reduce_case(case, max_steps=400)
    # still failing after reduction
    from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
    from hamiltonianir.validation.inject import SignFlipInterpreter
    system = PhysicalSystem.from_doc(parse_doc(reduced.doc))
    assert len(system.particles) == len(reduced.positions)
    if reduced.inject_defect == "sign_flip:bonds" and \
            any(t.name == "bonds" for t in system.terms):
        wrapped = SignFlipInterpreter(NumPyReferenceInterpreter(system),
                                      "bonds")
    else:
        wrapped = None
    outcomes = run_checks(system, reduced.positions, reduced.lambdas,
                          rule_ids=list(reduced.expected_rules),
                          interpreter=wrapped)
    assert any(o.status == "fail" for o in outcomes)
    # strictly smaller or equal in both axes
    assert len(reduced.doc["particles"]) <= 6
    assert len(reduced.doc["energy_terms"]) <= 3
    payload = reduced_case_to_json(reduced)
    assert payload["n_particles"] == len(reduced.doc["particles"])
    assert payload["reduction_history"] == reduced.history


def test_reducer_rejects_non_failing_start():
    doc_dict, pos, lambdas = _case_doc()
    case = ReductionCase(doc=doc_dict, positions=pos, lambdas=lambdas,
                         expected_rules=("force_gradient_consistency",))
    with pytest.raises(RuntimeError):
        reduce_case(case)


def test_defect_suite_acceptance():
    """M2 Gate criteria: all M0-claimable defects detected, zero clean
    false positives; future-capability defects honestly not claimed."""
    suite = run_full_defect_suite()
    s = suite["summary"]
    assert s["total_defined"] == len(DEFECT_LIBRARY)
    assert s["claimable_in_m0"] == 4
    assert s["detected"] == 4
    assert s["false_positives_on_clean"] == 0
    assert s["deferred_to_future_capability"] == 4
    by_id = {d["id"]: d for d in suite["defects"]}
    assert by_id["force_sign_reversal"]["localized_to"]
    assert by_id["force_sign_reversal"]["smallest_known_case"]
    for d in suite["defects"]:
        if d["detected"] is None:
            assert "note" in d
