"""Physical IR v0.1 / v0.2 — serialized-form schema (pydantic models).

v0.2 (ADR-005) adds, backward compatibly: per-particle LJ parameters and
per-entry parameter tables for the imported-host-system operators
(TABLE_OPERATORS). Every v0.1 document is still a valid document.

This is the single source of truth for the on-disk IR (construction plan
decision D1): the JSON Schema in schemas/physical-ir-v0.json is *exported*
from these models, never hand-written. All models are frozen and forbid
unknown fields, so the serialized format is strict and versioned.

Structural + referential validation happens HERE, once; downstream layers
(core objects, backends) consume already-validated documents.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from hamiltonianir.errors import (
    DanglingReferenceError,
    SemanticsError,
    UnsupportedFeatureError,
)
from hamiltonianir.units import assert_canonical_kind

# (magnitude, unit) pairs; serialized as 2-element arrays.
Quantity = tuple[float, str]

# M0 operator set. The operator registry (operators/) must match exactly;
# a unit test asserts the two stay in sync.
M0_OPERATORS = frozenset({"harmonic_bond", "lennard_jones", "coulomb_direct"})

# ADR-005 table operators (schema v0.2): parameters come per entry (bond,
# angle, torsion, exception) instead of one global set per term.
BONDED_TABLE_OPERATORS = frozenset({"harmonic_bond_table",
                                    "harmonic_angle_table",
                                    "periodic_torsion_table"})
TABLE_OPERATORS = BONDED_TABLE_OPERATORS | {"nonbonded_lb_nocutoff"}
SUPPORTED_OPERATORS = M0_OPERATORS | TABLE_OPERATORS


class _Doc(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ParticleDoc(_Doc):
    id: str
    species: str
    mass: Quantity
    charge: Quantity
    # v0.2: per-particle Lennard-Jones parameters, consumed only by
    # nonbonded_lb_nocutoff (Lorentz-Berthelot combination)
    lj_sigma: Quantity | None = None
    lj_epsilon: Quantity | None = None


class ParameterDoc(_Doc):
    name: str
    value: Quantity
    # Dimension is checked against the referencing operator's contract at
    # binding time (batch 3); the same parameter may legitimately be reused
    # only where dimensions agree.


class BondDoc(_Doc):
    a: str
    b: str

    @model_validator(mode="after")
    def _no_self_bond(self) -> "BondDoc":
        if self.a == self.b:
            raise DanglingReferenceError(
                f"bond endpoints must differ, got {self.a!r}=={self.b!r}",
                code="HI-REF-004")
        return self


class TopologyDoc(_Doc):
    bonds: tuple[BondDoc, ...] = ()


class BoundaryDoc(_Doc):
    type: Literal["vacuum", "periodic"]
    box_lengths: tuple[Quantity, Quantity, Quantity] | None = None

    @model_validator(mode="after")
    def _boundary_consistent(self) -> "BoundaryDoc":
        if self.type == "periodic":
            if self.box_lengths is None:
                raise SemanticsError(
                    "periodic boundary requires box_lengths",
                    code="HI-SEM-001")
        else:  # vacuum
            if self.box_lengths is not None:
                raise SemanticsError(
                    "vacuum boundary must not declare box_lengths",
                    code="HI-SEM-001")
        if self.box_lengths is not None:
            for i, (v, unit) in enumerate(self.box_lengths):
                assert_canonical_kind(
                    unit, "length",
                    what=f"box_lengths[{i}]")
                if not v > 0.0:
                    raise SemanticsError(
                        f"box_lengths[{i}] must be positive, got {v}",
                        code="HI-SEM-002")
        return self


class SelectionDoc(_Doc):
    # "table_entries" (v0.2): the atoms are the rows of the term's table
    kind: Literal["all_pairs", "topology_bonds", "pair_list", "atom_list",
                  "table_entries"]
    # pairs excluded from an all_pairs selection (symmetrized + deduped at
    # core build; rejected here if self-pairs or unknown ids)
    exclude: tuple[tuple[str, str], ...] = ()
    # explicit pair list for kind == "pair_list"
    pairs: tuple[tuple[str, str], ...] = ()
    # explicit atom list for kind == "atom_list"
    atoms: tuple[str, ...] = ()


class LambdaScalingDoc(_Doc):
    """Linear lambda interpolation: U(lambda) = (1-t)U_A + t U_B with
    t = lambda. M0 locks endpoints so that t in [0, 1] applies directly."""
    lambda_name: str
    endpoints_a: tuple[str, ...]
    endpoints_b: tuple[str, ...]


class TableDoc(_Doc):
    """Per-entry parameter table (v0.2). Row r applies `values[r]` to the
    particle tuple `atoms[r]`; `columns` are (name, unit) pairs in the
    order the operator's table contract expects."""
    columns: tuple[tuple[str, str], ...]
    atoms: tuple[tuple[str, ...], ...]
    values: tuple[tuple[float, ...], ...]


class EnergyTermDoc(_Doc):
    name: str
    operator: str
    selection: SelectionDoc
    parameter_refs: tuple[str, ...] | None = None
    lambda_scaling: LambdaScalingDoc | None = None
    table: TableDoc | None = None

    @model_validator(mode="after")
    def _binding_mode(self) -> "EnergyTermDoc":
        if self.operator not in SUPPORTED_OPERATORS:
            raise UnsupportedFeatureError(
                f"operator {self.operator!r} is not in the supported "
                f"operator set {sorted(SUPPORTED_OPERATORS)}",
                code="HI-CAP-001")
        if (self.parameter_refs is None) == (self.lambda_scaling is None):
            raise SemanticsError(
                f"term {self.name!r}: exactly one of parameter_refs or "
                "lambda_scaling must be given",
                code="HI-SEM-001")
        if self.operator in TABLE_OPERATORS:
            if self.table is None:
                raise SemanticsError(
                    f"term {self.name!r}: operator {self.operator!r} needs "
                    "a table", code="HI-SEM-001")
            if self.lambda_scaling is not None:
                raise UnsupportedFeatureError(
                    f"term {self.name!r}: table operators carry no lambda "
                    "(ADR-005 v0.1)", code="HI-CAP-002")
            want = ("table_entries"
                    if self.operator in BONDED_TABLE_OPERATORS
                    else "all_pairs")
            if self.selection.kind != want:
                raise SemanticsError(
                    f"term {self.name!r}: operator {self.operator!r} needs "
                    f"selection kind {want!r}", code="HI-SEM-001")
            if self.selection.exclude or self.selection.pairs or \
                    self.selection.atoms:
                raise SemanticsError(
                    f"term {self.name!r}: table operators take their "
                    "entries/exceptions from the table, not the selection",
                    code="HI-SEM-001")
            n = len(self.table.atoms)
            if len(self.table.values) != n:
                raise SemanticsError(
                    f"term {self.name!r}: table has {n} atom rows but "
                    f"{len(self.table.values)} value rows",
                    code="HI-SEM-001")
            width = len(self.table.columns)
            for r, row in enumerate(self.table.values):
                if len(row) != width:
                    raise SemanticsError(
                        f"term {self.name!r}: table row {r} has {len(row)} "
                        f"values for {width} columns", code="HI-SEM-001")
        else:
            if self.table is not None:
                raise SemanticsError(
                    f"term {self.name!r}: operator {self.operator!r} does "
                    "not take a table", code="HI-SEM-001")
            if self.selection.kind == "table_entries":
                raise SemanticsError(
                    f"term {self.name!r}: selection kind 'table_entries' "
                    "needs a table operator", code="HI-SEM-001")
        return self


class LambdaParameterDoc(_Doc):
    name: str
    lower: float = 0.0
    upper: float = 1.0

    @model_validator(mode="after")
    def _m0_lock(self) -> "LambdaParameterDoc":
        if (self.lower, self.upper) != (0.0, 1.0):
            raise UnsupportedFeatureError(
                f"lambda parameter {self.name!r}: M0 only supports the "
                "endpoint range [0, 1]",
                code="HI-CAP-002")
        return self


class SemanticsDoc(_Doc):
    # M0 locks these to canonical tokens; lifting any of them is an ADR.
    coordinate_unit: Literal["nm"] = "nm"
    energy_unit: Literal["kJ/mol"] = "kJ/mol"
    charge_unit: Literal["e"] = "e"
    electrostatics: Literal["direct_no_cutoff"] = "direct_no_cutoff"
    periodicity: Literal["vacuum", "orthorhombic_min_image"] = "vacuum"
    cutoff_policy: Literal["none"] = "none"


class PhysicalSystemDoc(_Doc):
    schema_version: Literal["0.1", "0.2"]
    name: str
    particles: tuple[ParticleDoc, ...]
    parameters: tuple[ParameterDoc, ...] = ()
    topology: TopologyDoc = Field(default_factory=TopologyDoc)
    boundary: BoundaryDoc
    energy_terms: tuple[EnergyTermDoc, ...] = ()
    lambda_parameters: tuple[LambdaParameterDoc, ...] = ()
    semantics: SemanticsDoc = Field(default_factory=SemanticsDoc)

    @model_validator(mode="after")
    def _cross_check(self) -> "PhysicalSystemDoc":
        if not self.particles:
            raise SemanticsError("system must declare at least one particle",
                                 code="HI-SCH-003")

        ids = [p.id for p in self.particles]
        if len(set(ids)) != len(ids):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise DanglingReferenceError(
                f"duplicate particle ids: {dupes}", code="HI-REF-002")
        idset = set(ids)

        param_names = [p.name for p in self.parameters]
        if len(set(param_names)) != len(param_names):
            dupes = sorted({n for n in param_names if param_names.count(n) > 1})
            raise DanglingReferenceError(
                f"duplicate parameter names: {dupes}", code="HI-REF-005")
        params = set(param_names)

        term_names = [t.name for t in self.energy_terms]
        if len(set(term_names)) != len(term_names):
            dupes = sorted({n for n in term_names if term_names.count(n) > 1})
            raise DanglingReferenceError(
                f"duplicate energy term names: {dupes}", code="HI-REF-006")

        def check_pair(a: str, b: str, where: str) -> None:
            for pid in (a, b):
                if pid not in idset:
                    raise DanglingReferenceError(
                        f"{where}: unknown particle id {pid!r}",
                        code="HI-REF-003")
            if a == b:
                raise DanglingReferenceError(
                    f"{where}: self-pair {a!r} not allowed",
                    code="HI-REF-004")

        for i, bond in enumerate(self.topology.bonds):
            check_pair(bond.a, bond.b, f"topology.bonds[{i}]")

        for t in self.energy_terms:
            sel = t.selection
            if sel.kind == "all_pairs":
                for i, (a, b) in enumerate(sel.exclude):
                    check_pair(a, b, f"term {t.name!r} selection.exclude[{i}]")
            elif sel.kind == "pair_list":
                if not sel.pairs:
                    raise SemanticsError(
                        f"term {t.name!r}: pair_list selection needs pairs",
                        code="HI-SEM-001")
                for i, (a, b) in enumerate(sel.pairs):
                    check_pair(a, b, f"term {t.name!r} selection.pairs[{i}]")
            elif sel.kind == "atom_list":
                if not sel.atoms:
                    raise SemanticsError(
                        f"term {t.name!r}: atom_list selection needs atoms",
                        code="HI-SEM-001")
                for pid in sel.atoms:
                    if pid not in idset:
                        raise DanglingReferenceError(
                            f"term {t.name!r}: unknown particle id {pid!r}",
                            code="HI-REF-003")
            # topology_bonds: ids are validated through topology above.
            if t.table is not None:
                for r, row in enumerate(t.table.atoms):
                    for pid in row:
                        if pid not in idset:
                            raise DanglingReferenceError(
                                f"term {t.name!r} table row {r}: unknown "
                                f"particle id {pid!r}", code="HI-REF-003")
                    if len(set(row)) != len(row):
                        raise DanglingReferenceError(
                            f"term {t.name!r} table row {r}: repeated "
                            f"particle id in {list(row)}", code="HI-REF-004")

            refs: list[str] = []
            if t.parameter_refs is not None:
                refs = list(t.parameter_refs)
            else:
                ls = t.lambda_scaling
                refs = list(ls.endpoints_a) + list(ls.endpoints_b)
            for r in refs:
                if r not in params:
                    raise DanglingReferenceError(
                        f"term {t.name!r}: unknown parameter {r!r}",
                        code="HI-REF-001")

        lam_names = {lp.name for lp in self.lambda_parameters}
        for t in self.energy_terms:
            if t.lambda_scaling is not None and \
                    t.lambda_scaling.lambda_name not in lam_names:
                raise DanglingReferenceError(
                    f"term {t.name!r}: unknown lambda parameter "
                    f"{t.lambda_scaling.lambda_name!r}",
                    code="HI-REF-007")

        # particle quantity dimensions
        for p in self.particles:
            assert_canonical_kind(p.mass[1], "mass",
                                  what=f"particle {p.id!r} mass")
            assert_canonical_kind(p.charge[1], "charge",
                                  what=f"particle {p.id!r} charge")
            if p.lj_sigma is not None:
                assert_canonical_kind(p.lj_sigma[1], "length",
                                      what=f"particle {p.id!r} lj_sigma")
            if p.lj_epsilon is not None:
                assert_canonical_kind(p.lj_epsilon[1], "energy",
                                      what=f"particle {p.id!r} lj_epsilon")

        # v0.2 features require the v0.2 schema version
        uses_v02 = any(t.table is not None for t in self.energy_terms) or \
            any(p.lj_sigma is not None or p.lj_epsilon is not None
                for p in self.particles)
        if uses_v02 and self.schema_version != "0.2":
            raise SemanticsError(
                "per-particle LJ parameters and table terms need "
                "schema_version '0.2'", code="HI-SEM-001")
        if any(t.operator in TABLE_OPERATORS for t in self.energy_terms) \
                and self.boundary.type != "vacuum":
            raise UnsupportedFeatureError(
                "table operators support vacuum boundaries only "
                "(ADR-005 v0.1)", code="HI-CAP-001")

        # semantics <-> boundary consistency
        wants = "orthorhombic_min_image" if self.boundary.type == "periodic" \
            else "vacuum"
        if self.semantics.periodicity != wants:
            raise SemanticsError(
                f"semantics.periodicity={self.semantics.periodicity!r} "
                f"conflicts with boundary.type={self.boundary.type!r}",
                code="HI-SEM-001")
        return self
