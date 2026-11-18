"""HIR core runtime objects (#003).

Built from already-validated PhysicalSystemDoc. Responsibilities:
- canonical ordering (particles sorted by id; positions rows follow it),
- unit conversion to canonical floats,
- pair normalization (symmetrize, dedupe, i < j),
- selection resolution to concrete index sets / pair lists.

Deeper physics binding (operator parameter contracts) lives in
operators/ (batch 3); this layer is purely structural.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from hamiltonianir.errors import DanglingReferenceError
from hamiltonianir.hir.schema import (
    BoundaryDoc,
    EnergyTermDoc,
    PhysicalSystemDoc,
    SemanticsDoc,
    SelectionDoc,
)
from hamiltonianir.units import to_canonical


@dataclass(frozen=True)
class ParticleTable:
    ids: tuple[str, ...]
    species: tuple[str, ...]
    masses_u: tuple[float, ...]
    charges_e: tuple[float, ...]
    # v0.2 (ADR-005): per-particle LJ parameters in canonical units; None
    # when the document declares none (all-or-nothing is checked at binding)
    lj_sigma_nm: tuple[float | None, ...] | None = None
    lj_epsilon_kjmol: tuple[float | None, ...] | None = None
    _index: dict[str, int] = field(default_factory=dict, compare=False,
                                   repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_index", {pid: i for i, pid in
                                            enumerate(self.ids)})

    def __len__(self) -> int:
        return len(self.ids)

    def index(self, pid: str) -> int:
        try:
            return self._index[pid]
        except KeyError:
            raise DanglingReferenceError(
                f"unknown particle id {pid!r}", code="HI-REF-003") from None


@dataclass(frozen=True)
class Topology:
    bonds: tuple[tuple[str, str], ...]  # each normalized (lo, hi), sorted, deduped

    def pairs(self) -> tuple[tuple[str, str], ...]:
        return self.bonds


@dataclass(frozen=True)
class Boundary:
    mode: str  # "vacuum" | "periodic"
    box_nm: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class LambdaParameter:
    name: str
    lower: float = 0.0
    upper: float = 1.0

    def contains(self, value: float) -> bool:
        return self.lower <= value <= self.upper


@dataclass(frozen=True)
class Parameter:
    """A named parameter with its value converted to canonical units; the
    original unit string is retained for dimensional checks at binding."""
    name: str
    value: float  # canonical (kind implied by referencing operator)
    unit: str


def _normalized_pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


@dataclass(frozen=True)
class ResolvedSelection:
    atoms: tuple[int, ...]                  # sorted ascending
    pairs: tuple[tuple[int, int], ...]      # normalized i<j, sorted


def resolve_selection(sel: SelectionDoc, particles: ParticleTable,
                      topology: Topology) -> ResolvedSelection:
    n = len(particles)
    if sel.kind == "all_pairs":
        excluded = {_normalized_pair(particles.index(a), particles.index(b))
                    for a, b in sel.exclude}
        pairs = sorted((i, j) for i in range(n) for j in range(i + 1, n)
                       if (i, j) not in excluded)
        return ResolvedSelection(atoms=tuple(range(n)), pairs=tuple(pairs))
    if sel.kind == "topology_bonds":
        pairs = sorted(_normalized_pair(particles.index(a), particles.index(b))
                       for a, b in topology.pairs())
        # dedupe (doc layer guarantees validity; normalization may collapse
        # mirrored duplicates like [A,B] and [B,A])
        pairs = sorted(set(pairs))
        atoms = tuple(sorted({i for p in pairs for i in p}))
        return ResolvedSelection(atoms=atoms, pairs=tuple(pairs))
    if sel.kind == "pair_list":
        pairs = sorted({_normalized_pair(particles.index(a),
                                         particles.index(b))
                        for a, b in sel.pairs})
        atoms = tuple(sorted({i for p in pairs for i in p}))
        return ResolvedSelection(atoms=atoms, pairs=tuple(pairs))
    if sel.kind == "atom_list":
        atoms = tuple(sorted({particles.index(a) for a in sel.atoms}))
        return ResolvedSelection(atoms=atoms, pairs=())
    if sel.kind == "table_entries":
        # the entries live in the term's table; table operators bind them
        # directly (operators/table.py)
        return ResolvedSelection(atoms=(), pairs=())
    raise AssertionError(f"unreachable selection kind {sel.kind!r}")


# --- atom-set algebra over resolved selections (used by tests & analysis) ---

def union_atoms(a: ResolvedSelection, b: ResolvedSelection) -> tuple[int, ...]:
    return tuple(sorted(set(a.atoms) | set(b.atoms)))


def intersection_atoms(a: ResolvedSelection,
                       b: ResolvedSelection) -> tuple[int, ...]:
    return tuple(sorted(set(a.atoms) & set(b.atoms)))


def difference_atoms(a: ResolvedSelection,
                     b: ResolvedSelection) -> tuple[int, ...]:
    return tuple(sorted(set(a.atoms) - set(b.atoms)))


@dataclass(frozen=True)
class PhysicalSystem:
    name: str
    particles: ParticleTable
    topology: Topology
    boundary: Boundary
    parameters: dict[str, Parameter]
    terms: tuple[EnergyTermDoc, ...]
    lambda_parameters: dict[str, LambdaParameter]
    semantics: SemanticsDoc

    @classmethod
    def from_doc(cls, doc: PhysicalSystemDoc) -> "PhysicalSystem":
        # canonical particle order: sorted by id
        parts = sorted(doc.particles, key=lambda p: p.id)
        particles = ParticleTable(
            ids=tuple(p.id for p in parts),
            species=tuple(p.species for p in parts),
            masses_u=tuple(to_canonical(p.mass[0], p.mass[1], "mass")
                           for p in parts),
            charges_e=tuple(to_canonical(p.charge[0], p.charge[1], "charge")
                            for p in parts),
            lj_sigma_nm=(tuple(None if p.lj_sigma is None else
                               to_canonical(p.lj_sigma[0], p.lj_sigma[1],
                                            "length") for p in parts)
                         if any(p.lj_sigma is not None for p in parts)
                         else None),
            lj_epsilon_kjmol=(tuple(None if p.lj_epsilon is None else
                                    to_canonical(p.lj_epsilon[0],
                                                 p.lj_epsilon[1], "energy")
                                    for p in parts)
                              if any(p.lj_epsilon is not None for p in parts)
                              else None),
        )
        bonds = sorted({_normalized_pair(b.a, b.b) for b in doc.topology.bonds})
        topology = Topology(bonds=tuple(bonds))
        if doc.boundary.type == "periodic":
            assert doc.boundary.box_lengths is not None
            box = tuple(to_canonical(v, u, "length")
                        for v, u in doc.boundary.box_lengths)
            boundary = Boundary(mode="periodic", box_nm=box)
        else:
            boundary = Boundary(mode="vacuum")
        # Parameter values cannot be canonicalized here: their dimension
        # depends on the referencing operator's contract. Binding
        # (operators/, batch 3) performs the dimension check + conversion.
        parameters = {
            p.name: Parameter(name=p.name, value=p.value[0], unit=p.value[1])
            for p in doc.parameters
        }
        lambda_params = {lp.name: LambdaParameter(lp.name, lp.lower, lp.upper)
                         for lp in doc.lambda_parameters}
        return cls(
            name=doc.name,
            particles=particles,
            topology=topology,
            boundary=boundary,
            parameters=parameters,
            terms=tuple(doc.energy_terms),
            lambda_parameters=lambda_params,
            semantics=doc.semantics,
        )

    def resolve(self, term: EnergyTermDoc) -> ResolvedSelection:
        return resolve_selection(term.selection, self.particles, self.topology)
