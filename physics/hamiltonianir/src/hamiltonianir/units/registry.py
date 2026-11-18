"""Unit parsing, dimension checking and conversion.

pint is used ONLY at this API boundary (construction plan decision D2):
parsed, dimension-checked, converted to canonical units — then never seen
again. IR objects and numerics store plain floats in canonical units.
"""

from __future__ import annotations

import pint

from hamiltonianir.errors import UnitError

_UREG = pint.UnitRegistry()


def _ensure_defined(definition: str) -> None:
    """Define a unit in the registry if pint does not already provide it."""
    name = definition.split("=")[0].strip()
    try:
        _UREG.parse_units(name)
    except pint.errors.UndefinedUnitError:
        _UREG.define(definition)


# CODATA-2018 exact elementary charge; pint does not ship it as a unit.
_ensure_defined("elementary_charge = 1.602176634e-19 coulomb")
_ensure_defined("dalton = 1.66053906660e-27 kilogram")

# Short tokens that pint cannot parse reliably on its own.
_ALIASES = {
    "e": "elementary_charge",
    "u": "dalton",
    "amu": "dalton",
    "Da": "dalton",
    "Å": "angstrom",
}


def parse_unit(unit: str) -> pint.Unit:
    if not isinstance(unit, str) or not unit.strip():
        raise UnitError(f"unit must be a non-empty string, got {unit!r}",
                        code="HI-UNT-002")
    name = _ALIASES.get(unit.strip(), unit.strip())
    try:
        return _UREG.parse_units(name)
    except pint.errors.UndefinedUnitError as exc:
        raise UnitError(f"unparseable unit string {unit!r}",
                        code="HI-UNT-002") from exc
    except Exception as exc:  # malformed expressions, bad exponents, ...
        raise UnitError(f"unparseable unit string {unit!r}: {exc}",
                        code="HI-UNT-002") from exc


def dimension_key(unit: str) -> str:
    """Dimensionality string; two units are dimensionally compatible iff
    their keys are equal."""
    return str(parse_unit(unit).dimensionality)


def assert_compatible(unit: str, expected_unit: str, *, what: str) -> None:
    got, want = dimension_key(unit), dimension_key(expected_unit)
    if got != want:
        raise UnitError(
            f"{what}: unit {unit!r} has dimension {got}, "
            f"expected the dimension of {expected_unit!r} ({want})",
            code="HI-UNT-001", context={"unit": unit, "expected": expected_unit})


def convert(value: float, unit: str, target: str) -> float:
    u_from = parse_unit(unit)
    u_to = parse_unit(target)
    try:
        q = (value * u_from).to(u_to)
    except pint.errors.DimensionalityError as exc:
        raise UnitError(
            f"cannot convert {value} {unit!r} to {target!r}: {exc}",
            code="HI-UNT-001") from exc
    return float(q.magnitude)
