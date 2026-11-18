"""M0/M3-safe optimization passes.

Design rule (plan WP3): only transformations whose safety is provable by
construction on the M0 grammar. No kernel fusion, no neighbor sharing, no
lambda-state caching — those need the error models of later milestones.

- ExclusionDedupPass: dedupe + symmetrize all_pairs exclusions. Pure
  canonicalization; identical pair set -> identical physics.
- DeadTermEliminationPass: drop terms whose selection resolves to zero
  pairs (they contribute exactly 0 energy and 0 force by construction).
  Lambda-scaled terms are never removed (endpoint declaration is part of
  the model).
- PairOrderCanonicalizationPass: sort each term's declared pair/exclusion
  lists. Runtime resolution already sorts; this canonicalizes serialized
  artifacts. Pair sets are reordered, never changed.
"""

from __future__ import annotations

import dataclasses

from hamiltonianir.hir.core import PhysicalSystem
from hamiltonianir.passes.framework import (
    OptimizationPass,
    PassPrecondition,
)

dataclasses_replace = dataclasses.replace


def _sorted_pair(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a <= b else (b, a)


class ExclusionDedupPass(OptimizationPass):
    pass_id = "exclusion_dedup"
    pass_version = "1.0"
    preconditions = (
        PassPrecondition("all_pairs_selection",
                         "every term selection is all_pairs or has no "
                         "exclude list to canonicalize"),
    )

    def check_preconditions(self, system: PhysicalSystem) -> str | None:
        for t in system.terms:
            if t.selection.kind == "atom_list":
                return (f"term {t.name!r}: atom_list selections carry no "
                        "exclusions to canonicalize")
        return None

    def apply(self, system: PhysicalSystem):
        terms = []
        deduped = 0
        for t in system.terms:
            sel = t.selection
            if sel.kind == "all_pairs" and sel.exclude:
                pairs = sorted({_sorted_pair(*p) for p in sel.exclude})
                deduped += len(sel.exclude) - len(pairs)
                terms.append(t.model_copy(update={
                    "selection": sel.model_copy(
                        update={"exclude": tuple(pairs)})}))
            else:
                terms.append(t)
        new = dataclasses_replace(system, terms=tuple(terms))
        return new, {"deduped_exclusion_entries": deduped}


class DeadTermEliminationPass(OptimizationPass):
    pass_id = "dead_term_elimination"
    pass_version = "1.0"
    preconditions = (
        PassPrecondition("zero_measure_only",
                         "only remove terms whose selection resolves to "
                         "zero pairs; lambda-scaled terms are never "
                         "removed (their endpoint declaration is part of "
                         "the model)"),
    )

    def check_preconditions(self, system: PhysicalSystem) -> str | None:
        return None  # applicable to every M0 system

    def apply(self, system: PhysicalSystem):
        keep = []
        removed = []
        for t in system.terms:
            if t.lambda_scaling is not None or t.table is not None:
                # table terms (ADR-005) carry their entries in the table;
                # an empty pair resolution says nothing about them
                keep.append(t)
                continue
            resolved = system.resolve(t)
            if not resolved.pairs:
                removed.append(t.name)
            else:
                keep.append(t)
        new = dataclasses_replace(system, terms=tuple(keep))
        return new, {"removed_terms": removed}


class PairOrderCanonicalizationPass(OptimizationPass):
    pass_id = "pair_order_canonicalization"
    pass_version = "1.0"
    preconditions = (
        PassPrecondition("selections_unchanged",
                         "pair sets are reordered, never added or removed"),
    )

    def check_preconditions(self, system: PhysicalSystem) -> str | None:
        return None

    def apply(self, system: PhysicalSystem):
        details = {"reordered_terms": []}
        terms = []
        for t in system.terms:
            sel = t.selection
            updates = {}
            if sel.kind == "all_pairs" and sel.exclude:
                updates["exclude"] = tuple(sorted(
                    _sorted_pair(*p) for p in sel.exclude))
            if sel.kind == "pair_list" and sel.pairs:
                updates["pairs"] = tuple(sorted(
                    _sorted_pair(*p) for p in sel.pairs))
            if updates:
                details["reordered_terms"].append(t.name)
                terms.append(t.model_copy(update={
                    "selection": sel.model_copy(update=updates)}))
            else:
                terms.append(t)
        new = dataclasses_replace(system, terms=tuple(terms))
        return new, details
