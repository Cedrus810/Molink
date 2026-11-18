"""IR normalization (#007).

Canonical form: particles sorted by id; parameters, terms and lambda
parameters sorted by name; every pair list (bonds, exclusions, explicit
pairs) normalized per-pair (lo, hi) and lexicographically sorted with
duplicates removed. Two documents describing the same model normalize to
byte-identical canonical JSON, hence the same content hash.
"""

from __future__ import annotations

from hamiltonianir.hir.schema import (
    PhysicalSystemDoc,
    SelectionDoc,
    TopologyDoc,
)


def _pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _normalized_pairs(pairs) -> tuple[tuple[str, str], ...]:
    return tuple(sorted({_pair(a, b) for a, b in pairs}))


def _normalize_selection(sel: SelectionDoc) -> SelectionDoc:
    updates = {}
    if sel.exclude:
        updates["exclude"] = _normalized_pairs(sel.exclude)
    if sel.pairs:
        updates["pairs"] = _normalized_pairs(sel.pairs)
    if sel.atoms:
        updates["atoms"] = tuple(sorted(set(sel.atoms)))
    return sel.model_copy(update=updates) if updates else sel


def normalize_doc(doc: PhysicalSystemDoc) -> PhysicalSystemDoc:
    updates: dict = {}
    if list(doc.particles) != sorted(doc.particles, key=lambda p: p.id):
        updates["particles"] = tuple(sorted(doc.particles, key=lambda p: p.id))
    if doc.topology.bonds:
        bonds = _normalized_pairs([(b.a, b.b) for b in doc.topology.bonds])
        updates["topology"] = TopologyDoc(bonds=[
            type(b)(a=a, b=b_) for b, (a, b_) in zip(doc.topology.bonds,
                                                     bonds)])
    terms = list(doc.energy_terms)
    normalized_terms = tuple(sorted(
        (t.model_copy(update={"selection": _normalize_selection(t.selection)})
         for t in terms), key=lambda t: t.name))
    updates["energy_terms"] = normalized_terms
    if doc.parameters:
        updates["parameters"] = tuple(sorted(doc.parameters,
                                             key=lambda p: p.name))
    if doc.lambda_parameters:
        updates["lambda_parameters"] = tuple(
            sorted(doc.lambda_parameters, key=lambda p: p.name))
    return doc.model_copy(update=updates)
