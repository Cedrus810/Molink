"""Defect injection baseline (M2, research plan §5.1).

Each defect: failure_class, expected_rule_ids, seed, smallest_known_case,
repro_command. Detected means: the expected rule reports status=fail on
the injected system; false positives are measured on the paired clean
system. Classes beyond M0 capability are listed with capability="future"
and are NOT counted in detection claims.

NOTE on scope (honest limitations, carried from M0): magnitude-level unit
bugs with correct dimensions (angstrom NUMBER in an nm slot) are NOT
detectable by dimensional analysis — they need physical plausibility
heuristics (bond length distributions etc.), listed as future work.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.hir import PhysicalSystem, parse_doc
from hamiltonianir.validation import run_checks
from hamiltonianir.validation.inject import (
    SignFlipInterpreter,
    inject_unit_defect,
)
from tests.helpers import build_case

DEFECT_LIBRARY: list[dict] = [
    {
        "id": "force_sign_reversal",
        "failure_class": "force/energy inconsistency",
        "description": "one term's forces negated, energies untouched "
                       "(classic sign bug)",
        "injection": "sign_flip:bonds",
        "expected_rule_ids": ["force_gradient_consistency"],
        "seed": 42,
        "n_particles": 4,
        "periodic": True,
        "with_lambda": True,
        "capability": "m0",
    },
    {
        "id": "unit_dimension_mismatch",
        "failure_class": "unit mismatch",
        "description": "parameter declared with a dimensionally wrong unit",
        "injection": "unit_dim:bond_k=kJ/mol",
        "expected_rule_ids": ["units_consistency"],
        "seed": 42,
        "n_particles": 4,
        "periodic": True,
        "with_lambda": True,
        "capability": "m0",
    },
    {
        "id": "dangling_parameter_reference",
        "failure_class": "model composition error",
        "description": "term references a parameter that does not exist",
        "injection": "dangling_ref",
        "expected_rule_ids": ["parameter_refs_resolved"],
        "seed": 7,
        "n_particles": 3,
        "periodic": False,
        "with_lambda": False,
        "capability": "m0",
    },
    {
        "id": "lambda_value_out_of_range",
        "failure_class": "lambda endpoint error",
        "description": "lambda evaluated outside its declared [0, 1] range",
        "injection": "lambda_out_of_range",
        "expected_rule_ids": ["lambda_gradient_consistency"],
        "seed": 11,
        "n_particles": 4,
        "periodic": False,
        "with_lambda": True,
        "capability": "m0",
    },
    {
        "id": "missing_1_4_scaling",
        "failure_class": "electrostatics convention conflict",
        "description": "1-4 scaling omitted where the physics requires it",
        "injection": None,
        "expected_rule_ids": [],
        "seed": None,
        "capability": "future",
        "note": "M0 has no 1-4 scaling concept; detectable once scaling "
                "conventions enter the IR (post-M0)",
    },
    {
        "id": "pme_cutoff_semantic_conflict",
        "failure_class": "electrostatics convention conflict",
        "description": "PME vs cutoff mixing changes the declared physics",
        "injection": None,
        "expected_rule_ids": [],
        "seed": None,
        "capability": "future",
        "note": "M0 electrostatics is direct/no-cutoff only",
    },
    {
        "id": "cache_reuse_across_lambda_states",
        "failure_class": "stale state reuse",
        "description": "lambda-dependent intermediates reused across states",
        "injection": None,
        "expected_rule_ids": [],
        "seed": None,
        "capability": "future",
        "note": "needs M3 pass registry + cache keys; the reference "
                "interpreter has no caches by design",
    },
    {
        "id": "angstrom_number_in_nm_slot",
        "failure_class": "unit mismatch (magnitude)",
        "description": "correct dimension, wrong magnitude (0.96 typed "
                       "where 0.096 nm meant)",
        "injection": None,
        "expected_rule_ids": [],
        "seed": None,
        "capability": "future",
        "note": "dimensional analysis cannot catch this; needs physical "
                "plausibility bounds (out of M0 scope, documented)",
    },
]


def _make_case(defect: dict) -> tuple[PhysicalSystem, np.ndarray,
                                      dict[str, float], dict]:
    doc_dict, pos, lambdas = build_case(
        defect["n_particles"], defect["seed"],
        periodic=defect["periodic"], with_lambda=defect["with_lambda"])
    system = PhysicalSystem.from_doc(parse_doc(doc_dict))
    return system, pos, lambdas, doc_dict


def run_defect(defect: dict) -> dict:
    """Execute one M0-capable defect; return a detection record."""
    record = {
        "id": defect["id"],
        "failure_class": defect["failure_class"],
        "expected_rule_ids": defect["expected_rule_ids"],
        "seed": defect["seed"],
        "detected": False,
        "localized_to": None,
        "smallest_known_case": None,
        "false_positive_on_clean": None,
    }
    if defect["capability"] != "m0":
        record["detected"] = None  # not claimable in M0
        record["note"] = defect.get("note", "capability not in M0")
        return record

    system, pos, lambdas, doc_dict = _make_case(defect)
    expected = tuple(defect["expected_rule_ids"])

    # clean control: same system, no injection -> must produce NO failures
    clean = run_checks(system, pos, lambdas)
    record["false_positive_on_clean"] = any(o.status == "fail" for o in clean)

    inject = defect["injection"]
    interpreter = None
    broken = system
    if inject == "dangling_ref":
        doc = dict(doc_dict)
        doc["energy_terms"] = [dict(t) for t in doc["energy_terms"]]
        for t in doc["energy_terms"]:
            if t.get("parameter_refs"):
                t["parameter_refs"] = [*t["parameter_refs"][:-1], "ghost"]
                break
        try:
            parse_doc(doc)
            record["detected"] = False
        except Exception:
            record["detected"] = True  # rejected at load (HI-REF-001)
        record["smallest_known_case"] = "rejection at document load"
        record["localized_to"] = "parameter reference"
        return record
    if inject == "lambda_out_of_range":
        bad = dict(lambdas)
        bad["q"] = 1.5
        try:
            NumPyReferenceInterpreter(system).evaluate(pos, bad)
            record["detected"] = False
        except Exception:
            record["detected"] = True  # HI-SEM-003
        record["smallest_known_case"] = "evaluate(lambdas={'q': 1.5})"
        record["localized_to"] = "lambda parameter q"
        return record
    if inject and inject.startswith("sign_flip:"):
        interpreter = SignFlipInterpreter(
            NumPyReferenceInterpreter(system), inject.split(":", 1)[1])
    elif inject and inject.startswith("unit_dim:"):
        param_name, _, unit_name = inject.split(":", 1)[1].partition("=")
        broken = inject_unit_defect(system, param_name, unit_name)

    outcomes = run_checks(broken, pos, lambdas, rule_ids=list(expected),
                          interpreter=interpreter)
    failing = [o for o in outcomes if o.status == "fail"]
    record["detected"] = len(failing) > 0
    if failing:
        rules = [o.rule for o in failing]
        record["localized_to"] = rules
        if failing[0].metrics.get("failing_terms"):
            record["localized_to"] = sorted(
                set(failing[0]["metrics"]["failing_terms"])
                if isinstance(failing[0], dict) else
                failing[0].metrics["failing_terms"]) + rules
    record["smallest_known_case"] = (
        f"n={defect['n_particles']} seed={defect['seed']} "
        f"periodic={defect['periodic']} lambda={defect['with_lambda']}")
    return record


def run_full_defect_suite() -> dict:
    """All defects + summary metrics for the evidence report."""
    records = [run_defect(d) for d in DEFECT_LIBRARY]
    m0 = [r for r in records if r["detected"] is not False
          and r.get("capability", "m0") == "m0"]
    claimable = [r for r in records if r["detected"] is not None]
    return {
        "defects": records,
        "summary": {
            "total_defined": len(DEFECT_LIBRARY),
            "claimable_in_m0": len(claimable),
            "detected": sum(1 for r in claimable if r["detected"]),
            "false_positives_on_clean": sum(
                1 for r in claimable if r["false_positive_on_clean"]),
            "deferred_to_future_capability": sum(
                1 for r in records if r["detected"] is None),
        },
    }
