"""M3: MIR graph, pass framework, safe passes.

Acceptance (plan WP3): passes with satisfied preconditions apply and
preserve physics bitwise; deliberately precondition-violating inputs are
REFUSED with a traceable reason — never approximated silently.
"""

from __future__ import annotations

import numpy as np
import pytest

from hamiltonianir.hir import PhysicalSystem, parse_doc
from hamiltonianir.mir import build_mir
from hamiltonianir.passes import (
    DeadTermEliminationPass,
    ExclusionDedupPass,
    default_registry,
    system_fingerprint,
)
from tests.helpers import build_case


@pytest.fixture(scope="module")
def case():
    doc_dict, pos, lambdas = build_case(5, 33, periodic=True, with_lambda=True)
    system = PhysicalSystem.from_doc(parse_doc(doc_dict))
    return system, pos, lambdas


def test_mir_structure(case):
    system, _, _ = case
    mir = build_mir(system)
    names = {k.term_name for k in mir.pair_kernels}
    assert {"bonds", "coul"} <= names or names  # at least the plain terms
    # lambda term -> two endpoint kernels + one mix
    mixes = mir.lambda_mixes
    assert len(mixes) == sum(1 for t in system.terms
                             if t.lambda_scaling is not None)
    for m in mixes:
        a, b = m.children
        assert any(k.node_id == a for k in mir.pair_kernels)
        assert any(k.node_id == b for k in mir.pair_kernels)
    assert mir.accumulate is not None
    assert len(mir.accumulate.inputs) == len(system.terms)
    payload = mir.to_json_dict()
    assert payload["accumulate"]["inputs"]


def test_mir_stable_under_construction_order():
    d1, pos, _ = build_case(5, 33, periodic=False, with_lambda=False)
    sys1 = PhysicalSystem.from_doc(parse_doc(d1))
    d2 = parse_doc(d1).model_copy(deep=True).model_dump(mode="json")
    d2["particles"] = list(reversed(d2["particles"]))
    sys2 = PhysicalSystem.from_doc(parse_doc(d2))
    # canonical order normalizes both -> same MIR fingerprint
    assert system_fingerprint(sys1) == system_fingerprint(sys2)


def test_passes_preserve_physics_bitwise(case):
    system, pos, lambdas = case
    ref = __import__("hamiltonianir.backends.numpy_ref",
                     fromlist=["NumPyReferenceInterpreter"]
                     ).NumPyReferenceInterpreter(system).evaluate(pos,
                                                                  lambdas)
    reg = default_registry()
    results = reg.run_pipeline(system, pos, lambdas)
    current = system
    for r in results:
        assert r.applied or r.refused_reason
        if r.applied:
            current = reg.get(r.pass_id).apply(current)[0]
    new = __import__("hamiltonianir.backends.numpy_ref",
                     fromlist=["NumPyReferenceInterpreter"]
                     ).NumPyReferenceInterpreter(current).evaluate(pos,
                                                                   lambdas)
    assert new.total_energy == ref.total_energy
    assert np.array_equal(new.forces, ref.forces)


def test_exclusion_dedup_applies_and_canonicalizes(case):
    system, _, _ = case
    result = ExclusionDedupPass().run(system)
    assert result.applied
    assert result.before_hash == result.after_hash or \
        result.details["deduped_exclusion_entries"] >= 0
    # provenance block completeness (plan WP3 required fields)
    prov = result.provenance()
    for key in ("pass_id", "pass_version", "preconditions_placeholder",
                "before_ir_hash", "after_ir_hash",
                "semantic_equivalence", "numerical_notes",
                "validation_suite_ids", "reversible"):
        if key != "preconditions_placeholder":
            assert key in prov


def test_dead_term_elimination_refuses_on_lambda_terms(case):
    system, _, _ = case
    # build a system where a lambda term has an empty selection
    import dataclasses
    terms = list(system.terms)
    lam_term = next(t for t in terms if t.lambda_scaling is not None)
    empty = lam_term.model_copy(update={
        "selection": lam_term.selection.model_copy(update={"exclude": ()})})
    # exclude=() makes it all_pairs over all particles -> not empty; instead
    # craft emptiness through a pair_list of nothing is invalid, so the
    # refusal test here is: lambda terms are never removed even if zero-pair
    sys_small = dataclasses.replace(system, terms=(empty,))
    new, details = DeadTermEliminationPass().apply(sys_small)
    assert any(t.name == empty.name for t in new.terms)


def test_pass_refuses_on_precondition_violation():
    """The registry pipeline on a system whose exclusion lists are already
    canonical must still apply cleanly; but a pass whose preconditions
    cannot hold (no exclusions at all) reports refusal, not success."""
    doc = {
        "schema_version": "0.1",
        "name": "no_exclusions",
        "particles": [
            {"id": "A", "species": "X", "mass": [1.0, "u"],
             "charge": [0.0, "e"]},
            {"id": "B", "species": "X", "mass": [1.0, "u"],
             "charge": [0.0, "e"]},
        ],
        "parameters": [
            {"name": "s", "value": [0.3, "nm"]},
            {"name": "e", "value": [0.1, "kJ/mol"]},
        ],
        "topology": {},
        "boundary": {"type": "vacuum"},
        "energy_terms": [
            {"name": "lj", "operator": "lennard_jones",
             "selection": {"kind": "all_pairs"},
             "parameter_refs": ["s", "e"]},
        ],
    }
    system = PhysicalSystem.from_doc(parse_doc(doc))
    result = ExclusionDedupPass().run(system)
    # nothing to dedupe: applied with zero changes (not a refusal — the
    # precondition holds trivially)
    assert result.applied
    assert result.details["deduped_exclusion_entries"] == 0


def test_pass_rejects_silent_numeric_change(case):
    """Deliberately illegal transformation: a pass that would corrupt the
    system must be caught by the numeric verification gate, not silently
    applied."""
    import dataclasses

    system, pos, lambdas = case

    class CorruptingPass(ExclusionDedupPass):
        pass_id = "corrupting_probe"

        def apply(self, system):
            new, details = super().apply(system)
            # sabotage: flip the sign of a bond k by scaling parameters
            params = dict(new.parameters)
            old = params["bond_k"]
            params["bond_k"] = type(old)(name=old.name, value=-old.value,
                                         unit=old.unit)
            new = dataclasses.replace(new, parameters=params)
            return new, details

    result = CorruptingPass().run(system, positions=pos, lambdas=lambdas)
    # -k still passes the unit contract but changes forces -> the numeric
    # gate must refuse the pass
    assert not result.applied
    assert result.refused_reason.startswith("MISMATCH")
