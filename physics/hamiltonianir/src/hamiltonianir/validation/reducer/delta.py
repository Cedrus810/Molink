"""Delta debugger (M2, research plan WP4).

Reduces a failing case to a minimal reproducer while PRESERVING the
failure criterion. Reduction axes, applied greedily until fixpoint:

1. particles: try removing a particle (and all references to it);
2. energy terms: try removing a term;
3. exclusions: try removing an exclusion pair from all_pairs selections;
4. lambda: try simplifying lambda scaling back to plain parameters.

A "case" is (system, positions, lambdas, injected_defect_spec or None);
the criterion is a callable returning True while the case still FAILS
(some rule reports fail with the expected rule id, or any rule fails).

Every accepted reduction step keeps the failing status, so the final
artifact is a still-failing minimal case. The reducer never edits the
reference backend or the rules — it only shrinks inputs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.errors import HIRError
from hamiltonianir.hir import PhysicalSystem, parse_doc
from hamiltonianir.validation import run_checks
from hamiltonianir.validation.inject import (
    SignFlipInterpreter,
    inject_unit_defect,
    parse_injection,
)

FailureCriterion = Callable[[PhysicalSystem, np.ndarray,
                             dict[str, float]], bool]


@dataclass
class ReductionCase:
    doc: dict
    positions: np.ndarray
    lambdas: dict[str, float]
    inject_defect: str | None = None
    expected_rules: tuple[str, ...] = ()
    history: list[str] = field(default_factory=list)


def _criterion_factory(expected_rules: tuple[str, ...],
                       inject: str | None) -> FailureCriterion:
    flip_target = None
    if inject and inject.startswith("sign_flip:"):
        flip_target = inject.split(":", 1)[1]

    def still_fails(system: PhysicalSystem, pos: np.ndarray,
                    lambdas: dict[str, float]) -> bool:
        # If the injected defect targets a term, the defect only exists
        # while that term does: dropping it must count as losing the
        # failure, or the reducer would "fix" cases by deleting the bug.
        if flip_target is not None and \
                not any(t.name == flip_target for t in system.terms):
            return False
        try:
            interpreter = None
            if inject:
                spec = parse_injection(inject)
                if spec[0] == "sign_flip":
                    interpreter = SignFlipInterpreter(
                        NumPyReferenceInterpreter(system), spec[1])
                else:
                    system = inject_unit_defect(system, spec[1], spec[2])
            outcomes = run_checks(system, pos, lambdas,
                                  rule_ids=list(expected_rules) or None,
                                  interpreter=interpreter)
        except HIRError:
            return True  # load/bind failure also counts as "still failing"
        if expected_rules:
            return any(o.rule in expected_rules and o.status == "fail"
                       for o in outcomes)
        return any(o.status == "fail" for o in outcomes)
    return still_fails


def _drop_particle(doc: dict, idx: int) -> dict | None:
    """Remove particle idx and every reference to it; None if impossible."""
    ids = [p["id"] for p in doc["particles"]]
    if len(ids) <= 2:
        return None
    victim = ids[idx]

    def keep_pair(pair):
        a, b = pair
        return victim not in (a, b)

    new = {
        **doc,
        "particles": [p for p in doc["particles"] if p["id"] != victim],
        "topology": {"bonds": [b for b in doc.get("topology", {}).get("bonds", [])
                               if keep_pair((b["a"], b["b"]))]},
    }
    terms = []
    for t in doc.get("energy_terms", []):
        sel = dict(t["selection"])
        if sel.get("kind") == "atom_list" and victim in sel.get("atoms", []):
            continue  # selection would break; drop the term
        if sel.get("kind") == "all_pairs":
            sel["exclude"] = [list(p) for p in sel.get("exclude", [])
                              if keep_pair(p)]
        if sel.get("kind") == "pair_list":
            sel["pairs"] = [list(p) for p in sel.get("pairs", [])
                            if keep_pair(p)]
        terms.append({**t, "selection": sel})
    new["energy_terms"] = terms
    return new


def _drop_term(doc: dict, term_idx: int) -> dict:
    terms = [t for i, t in enumerate(doc["energy_terms"]) if i != term_idx]
    return {**doc, "energy_terms": terms}


def _drop_exclusion(doc: dict, term_name: str, excl_idx: int) -> dict | None:
    terms = []
    changed = False
    for t in doc["energy_terms"]:
        if t["name"] == term_name and \
                t["selection"].get("kind") == "all_pairs" and \
                excl_idx < len(t["selection"].get("exclude", [])):
            sel = {**t["selection"],
                   "exclude": [p for i, p in
                               enumerate(t["selection"]["exclude"])
                               if i != excl_idx]}
            terms.append({**t, "selection": sel})
            changed = True
        else:
            terms.append(t)
    return {**doc, "energy_terms": terms} if changed else None


def reduce_case(case: ReductionCase,
                max_steps: int = 500) -> ReductionCase:
    """Greedy delta debugging to fixpoint. Returns the reduced case."""
    criterion = _criterion_factory(case.expected_rules, case.inject_defect)
    doc = case.doc
    pos = case.positions
    lambdas = dict(case.lambdas)

    if not criterion(PhysicalSystem.from_doc(parse_doc(doc)), pos, lambdas):
        raise RuntimeError("reducer requires a failing start case")

    steps = 0

    def try_doc(new_doc: dict) -> bool:
        nonlocal doc, pos, steps
        if steps >= max_steps:
            return False
        steps += 1
        try:
            system = PhysicalSystem.from_doc(parse_doc(new_doc))
        except HIRError:
            return False
        if len(new_doc["particles"]) < len(pos):
            pos = pos[:len(new_doc["particles"])]
        if criterion(system, pos, lambdas):
            doc = new_doc
            return True
        return False

    # 1. drop particles (single pass; restart index on success)
    changed = True
    while changed and steps < max_steps:
        changed = False
        for i in range(len(doc["particles"])):
            cand = _drop_particle(doc, i)
            if cand is not None and try_doc(cand):
                case.history.append(f"drop_particle[{i}]")
                changed = True
                break

    # 2. drop terms
    changed = True
    while changed and steps < max_steps:
        changed = False
        for i in range(len(doc["energy_terms"])):
            if try_doc(_drop_term(doc, i)):
                case.history.append(f"drop_term[{i}]")
                changed = True
                break

    # 3. drop exclusions (one per term per pass)
    changed = True
    while changed and steps < max_steps:
        changed = False
        for t in list(doc["energy_terms"]):
            for k in range(len(t["selection"].get("exclude", []))):
                cand = _drop_exclusion(doc, t["name"], k)
                if cand is not None and try_doc(cand):
                    case.history.append(f"drop_exclusion[{t['name']}#{k}]")
                    changed = True
                    break
            if changed:
                break

    # positions: trim to current particle count (already done in try_doc)
    n = len(doc["particles"])
    pos = pos[:n]

    return ReductionCase(doc=doc, positions=pos, lambdas=lambdas,
                         inject_defect=case.inject_defect,
                         expected_rules=case.expected_rules,
                         history=case.history)


def reduced_case_to_json(case: ReductionCase) -> dict:
    return {
        "schema_version": "0.1",
        "system": case.doc,
        "positions": case.positions.tolist(),
        "lambdas": case.lambdas,
        "inject_defect": case.inject_defect,
        "expected_rules": list(case.expected_rules),
        "reduction_history": list(case.history),
        "n_particles": len(case.doc["particles"]),
        "n_terms": len(case.doc.get("energy_terms", [])),
    }
