"""Operator registry. Must match hir.schema.SUPPORTED_OPERATORS exactly
(M0 operators + ADR-005 table operators; guarded by a unit test)."""

from hamiltonianir.errors import UnsupportedFeatureError
from hamiltonianir.operators.base import (
    BoundTerm,
    EnergyOperator,
    ParamSpec,
)
from hamiltonianir.operators.coulomb import CoulombDirectOperator
from hamiltonianir.operators.harmonic_bond import HarmonicBondOperator
from hamiltonianir.operators.lj import LennardJonesOperator
from hamiltonianir.operators.table import (
    HarmonicAngleTableOperator,
    HarmonicBondTableOperator,
    NonbondedLBNoCutoffOperator,
    PeriodicTorsionTableOperator,
)

_OPERATORS: dict[str, EnergyOperator] = {
    op.name: op
    for op in (HarmonicBondOperator(), LennardJonesOperator(),
               CoulombDirectOperator(), HarmonicBondTableOperator(),
               HarmonicAngleTableOperator(), PeriodicTorsionTableOperator(),
               NonbondedLBNoCutoffOperator())
}


def get_operator(name: str) -> EnergyOperator:
    try:
        return _OPERATORS[name]
    except KeyError:
        raise UnsupportedFeatureError(
            f"unknown operator {name!r}; registered: {sorted(_OPERATORS)}",
            code="HI-CAP-001") from None


def all_operators() -> dict[str, EnergyOperator]:
    return dict(_OPERATORS)


__all__ = [
    "BoundTerm",
    "EnergyOperator",
    "ParamSpec",
    "all_operators",
    "get_operator",
]
