"""Per-entry parameter table operators (ADR-005, schema v0.2).

Imported host systems carry one parameter set per bond / angle / torsion /
exception and per particle, which the M0 operators (one global parameter
set per term) cannot express. These operators keep the OpenMM energy
expressions verbatim, INCLUDING the 1/2 factors of the harmonic terms:

  harmonic_bond_table     U = sum 1/2 k (r - r0)^2        (M0 harmonic_bond
                                                           is k (r - r0)^2)
  harmonic_angle_table    U = sum 1/2 k (theta - theta0)^2
  periodic_torsion_table  U = sum k [1 + cos(n phi - phi0)]
  nonbonded_lb_nocutoff   U = sum_{i<j, not exception} [LJ_LB + k_e q_i q_j / r]
                            + sum_exceptions [LJ(sigma_e, eps_e)
                                              + k_e qprod_e / r]

The Coulomb constant k_e of nonbonded_lb_nocutoff is a declared scalar
parameter: an imported model keeps the constant of its source engine
instead of silently adopting this project's coulomb_direct constant.
"""

from __future__ import annotations

import numpy as np

from hamiltonianir.errors import SemanticsError
from hamiltonianir.hir.core import PhysicalSystem
from hamiltonianir.hir.schema import EnergyTermDoc
from hamiltonianir.operators.base import BoundTerm, EnergyOperator, ParamSpec
from hamiltonianir.units import assert_compatible, convert


class TableOperator(EnergyOperator):
    """Binds the scalar contract from parameter_refs and the per-entry
    contract from the term's table (columns in contract order, converted
    to canonical units)."""
    table_contract: tuple[ParamSpec, ...] = ()
    arity: int = 0
    allow_empty_table: bool = False

    def bind_term(self, term: EnergyTermDoc,
                  system: PhysicalSystem) -> BoundTerm:
        params = self._bind_refs(term, term.parameter_refs or (), system)
        table = term.table
        assert table is not None  # schema guarantees it
        names = tuple(c[0] for c in table.columns)
        expected = tuple(spec.name for spec in self.table_contract)
        if names != expected:
            raise SemanticsError(
                f"term {term.name!r}: operator {self.name!r} expects table "
                f"columns {list(expected)} in that order, got {list(names)}",
                code="HI-SEM-001")
        n = len(table.atoms)
        if n == 0 and not self.allow_empty_table:
            raise SemanticsError(
                f"term {term.name!r}: table has no entries",
                code="HI-SEM-001")
        for r, row in enumerate(table.atoms):
            if len(row) != self.arity:
                raise SemanticsError(
                    f"term {term.name!r} table row {r}: operator "
                    f"{self.name!r} takes {self.arity} particles, got "
                    f"{len(row)}", code="HI-SEM-001")
        values = np.asarray(table.values, dtype=np.float64).reshape(
            n, len(self.table_contract))
        columns: dict[str, np.ndarray] = {}
        for c, (spec, (cname, unit)) in enumerate(
                zip(self.table_contract, table.columns)):
            assert_compatible(
                unit, spec.unit,
                what=f"term {term.name!r} table column {cname!r}")
            columns[spec.name] = values[:, c] * convert(1.0, unit, spec.unit)
        index = system.particles.index
        indices = np.asarray([[index(a) for a in row] for row in table.atoms],
                             dtype=np.intp).reshape(n, self.arity)
        self._check_entries(term, columns, indices)
        extra = self._particle_arrays(term, system)
        return BoundTerm(term_name=term.name, operator=self.name, pairs=(),
                         atoms=tuple(sorted({int(i) for i in indices.ravel()})),
                         params=params, indices=indices, table=columns,
                         **extra)

    def _check_entries(self, term, columns, indices) -> None:
        if not all(np.all(np.isfinite(col)) for col in columns.values()):
            raise SemanticsError(
                f"term {term.name!r}: table contains non-finite values",
                code="HI-SEM-001")

    def _particle_arrays(self, term, system) -> dict:
        return {}


class HarmonicBondTableOperator(TableOperator):
    name = "harmonic_bond_table"
    arity = 2
    table_contract = (
        ParamSpec("k", "kJ/mol/nm**2", "spring constant (OpenMM convention)"),
        ParamSpec("r0", "nm", "equilibrium length"),
    )
    expression = "U = sum_bonds 1/2 k_b (r - r0_b)^2"
    differentiability = "smooth"
    assumptions = ("OpenMM HarmonicBondForce convention: the 1/2 factor is "
                   "part of the expression, unlike M0 harmonic_bond",)
    allowed_selections = frozenset({"table_entries"})


class HarmonicAngleTableOperator(TableOperator):
    name = "harmonic_angle_table"
    arity = 3
    table_contract = (
        ParamSpec("k", "kJ/mol/rad**2", "angle force constant"),
        ParamSpec("theta0", "rad", "equilibrium angle"),
    )
    expression = "U = sum_angles 1/2 k_a (theta - theta0_a)^2, theta at atom 2"
    differentiability = "smooth except at theta = 0, pi"
    assumptions = ("OpenMM HarmonicAngleForce convention; the middle "
                   "particle of each row is the vertex",)
    allowed_selections = frozenset({"table_entries"})


class PeriodicTorsionTableOperator(TableOperator):
    name = "periodic_torsion_table"
    arity = 4
    table_contract = (
        ParamSpec("periodicity", "dimensionless", "integer multiplicity n"),
        ParamSpec("phase", "rad", "phase offset phi0"),
        ParamSpec("k", "kJ/mol", "barrier amplitude"),
    )
    expression = "U = sum_torsions k_t [1 + cos(n_t phi - phi0_t)]"
    differentiability = "smooth except at collinear i-j-k or j-k-l"
    assumptions = ("OpenMM PeriodicTorsionForce convention; phi is the "
                   "IUPAC dihedral of the row's four particles",)
    allowed_selections = frozenset({"table_entries"})

    def _check_entries(self, term, columns, indices) -> None:
        super()._check_entries(term, columns, indices)
        n = columns["periodicity"]
        if not np.all((n >= 1) & (n == np.round(n))):
            raise SemanticsError(
                f"term {term.name!r}: torsion periodicity must be a "
                "positive integer", code="HI-SEM-001")


class NonbondedLBNoCutoffOperator(TableOperator):
    name = "nonbonded_lb_nocutoff"
    arity = 2
    allow_empty_table = True
    param_contract = (
        ParamSpec("coulomb_constant", "kJ*nm/mol/e**2",
                  "k_e of the source model (declared, not assumed)"),
    )
    table_contract = (
        ParamSpec("charge_product", "e**2", "exception q_i q_j"),
        ParamSpec("sigma", "nm", "exception sigma"),
        ParamSpec("epsilon", "kJ/mol", "exception epsilon"),
    )
    expression = ("U = sum_{i<j not exception} [4 eps_ij((s_ij/r)^12 - "
                  "(s_ij/r)^6) + k_e q_i q_j / r], s_ij = (s_i+s_j)/2, "
                  "eps_ij = sqrt(eps_i eps_j); exceptions use their own "
                  "(qprod, sigma, eps)")
    differentiability = "smooth for r > 0"
    assumptions = ("OpenMM NonbondedForce, NoCutoff, vacuum; all-zero "
                   "exceptions are exclusions",)
    allowed_selections = frozenset({"all_pairs"})

    def _check_entries(self, term, columns, indices) -> None:
        super()._check_entries(term, columns, indices)
        if len(indices):
            keys = {tuple(sorted(map(int, row))) for row in indices}
            if len(keys) != len(indices):
                raise SemanticsError(
                    f"term {term.name!r}: duplicate exception pairs",
                    code="HI-SEM-001")

    def _particle_arrays(self, term, system) -> dict:
        sig = system.particles.lj_sigma_nm
        eps = system.particles.lj_epsilon_kjmol
        if sig is None or eps is None or any(v is None for v in sig) or \
                any(v is None for v in eps):
            raise SemanticsError(
                f"term {term.name!r}: nonbonded_lb_nocutoff needs lj_sigma "
                "and lj_epsilon on every particle", code="HI-SEM-001")
        return {"particle_sigma": np.asarray(sig, dtype=np.float64),
                "particle_epsilon": np.asarray(eps, dtype=np.float64)}
