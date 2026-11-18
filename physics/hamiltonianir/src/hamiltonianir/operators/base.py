"""Operator contracts and term binding (#004).

Operators are DECLARATIVE: they own the parameter contract (names,
dimensions, canonical units), the symbolic expression, differentiability
class and assumptions. Numerical evaluation lives in
hamiltonianir.backends.numpy_ref.kernels — the reference backend — so other
backends (JAX, OpenMM in later milestones) can reimplement evaluation
against the same contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from hamiltonianir.errors import SemanticsError, UnsupportedFeatureError
from hamiltonianir.hir.core import PhysicalSystem
from hamiltonianir.hir.schema import EnergyTermDoc
from hamiltonianir.units import assert_compatible, convert


@dataclass(frozen=True)
class ParamSpec:
    """Contract entry. `unit` must be composed of canonical unit atoms
    (nm, kJ/mol, e, u, ps, K), e.g. "kJ/mol/nm**2" — binding converts any
    dimensionally compatible input unit into it."""
    name: str
    unit: str
    description: str = ""


@dataclass(frozen=True)
class BoundTerm:
    """Everything a kernel needs; physics already resolved and canonical."""
    term_name: str
    operator: str                       # kernel dispatch key
    pairs: tuple[tuple[int, int], ...]  # normalized i < j, sorted
    atoms: tuple[int, ...]
    params: dict[str, float]            # contract name -> canonical value
    lambda_name: str | None = None
    params_a: dict[str, float] | None = None
    params_b: dict[str, float] | None = None
    # ADR-005 table operators only: per-entry particle indices
    # (np.ndarray, rows x arity), per-entry canonical columns
    # ({name: np.ndarray}) and, for nonbonded_lb_nocutoff, per-particle
    # canonical sigma/epsilon arrays. Arrays are excluded from equality.
    indices: Any = field(default=None, compare=False)
    table: Any = field(default=None, compare=False)
    particle_sigma: Any = field(default=None, compare=False)
    particle_epsilon: Any = field(default=None, compare=False)


class EnergyOperator:
    name: str = ""
    param_contract: tuple[ParamSpec, ...] = ()
    expression: str = ""
    differentiability: str = "smooth"
    assumptions: tuple[str, ...] = ()
    allowed_selections: frozenset[str] = frozenset()

    def bind_term(self, term: EnergyTermDoc,
                  system: PhysicalSystem) -> BoundTerm:
        if term.selection.kind not in self.allowed_selections:
            raise SemanticsError(
                f"operator {self.name!r} does not support selection kind "
                f"{term.selection.kind!r} (term {term.name!r}); allowed: "
                f"{sorted(self.allowed_selections)}",
                code="HI-SEM-001")
        resolved = system.resolve(term)
        if not resolved.pairs:
            raise SemanticsError(
                f"term {term.name!r}: selection resolves to zero pairs",
                code="HI-SEM-001")

        if term.parameter_refs is not None:
            params = self._bind_refs(term, term.parameter_refs, system)
            return BoundTerm(term_name=term.name, operator=self.name,
                             pairs=resolved.pairs, atoms=resolved.atoms,
                             params=params)
        ls = term.lambda_scaling
        assert ls is not None
        params_a = self._bind_refs(term, ls.endpoints_a, system)
        params_b = self._bind_refs(term, ls.endpoints_b, system)
        return BoundTerm(term_name=term.name, operator=self.name,
                         pairs=resolved.pairs, atoms=resolved.atoms,
                         params={}, lambda_name=ls.lambda_name,
                         params_a=params_a, params_b=params_b)

    def _bind_refs(self, term: EnergyTermDoc, refs: tuple[str, ...],
                   system: PhysicalSystem) -> dict[str, float]:
        if len(refs) != len(self.param_contract):
            raise SemanticsError(
                f"term {term.name!r}: operator {self.name!r} expects exactly "
                f"{[s.name for s in self.param_contract]} "
                f"({len(self.param_contract)}) parameter refs in that order, "
                f"got {list(refs)}",
                code="HI-SEM-001")
        out: dict[str, float] = {}
        for spec, ref in zip(self.param_contract, refs):
            param = system.parameters[ref]  # existence checked at doc layer
            assert_compatible(
                param.unit, spec.unit,
                what=f"term {term.name!r} parameter {ref!r} (contract "
                     f"{spec.name!r})")
            out[spec.name] = convert(param.value, param.unit, spec.unit)
        return out


def registry_names(operators: Mapping[str, EnergyOperator]) -> frozenset[str]:
    return frozenset(operators)
