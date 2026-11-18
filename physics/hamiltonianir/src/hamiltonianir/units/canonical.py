"""Canonical unit system (construction plan D2).

Canonical units: length nm, energy kJ/mol, charge e, mass u, time ps,
temperature K — chosen to match OpenMM's native units for painless M1
cross-comparison. All numerics are float64 in canonical units; no runtime
unit arithmetic.
"""

from __future__ import annotations

from hamiltonianir.units.registry import assert_compatible, convert

# kind -> canonical short token (as stored in serialized IR)
CANONICAL_UNITS: dict[str, str] = {
    "length": "nm",
    "energy": "kJ/mol",
    "charge": "e",
    "mass": "u",
    "time": "ps",
    "temperature": "K",
}

# kind -> pint-parseable expression used for dimension comparison
CANONICAL_PINT: dict[str, str] = {
    "length": "nanometer",
    "energy": "kJ/mol",
    "charge": "elementary_charge",
    "mass": "dalton",
    "time": "picosecond",
    "temperature": "kelvin",
}


def assert_canonical_kind(unit: str, kind: str, *, what: str) -> None:
    """Raise HI-UNT-001 unless `unit` is dimensionally the given kind."""
    if kind not in CANONICAL_PINT:
        raise KeyError(f"unknown canonical kind {kind!r}")
    assert_compatible(unit, CANONICAL_PINT[kind], what=what)


def to_canonical(value: float, unit: str, kind: str) -> float:
    """Convert a value to the canonical unit of the given kind."""
    return convert(value, unit, CANONICAL_UNITS[kind])


def canonical_for_dimension(dim_key: str) -> str:
    """Canonical unit token whose dimensionality key equals `dim_key`
    (registry.dimension_key). Restricted to the six canonical kinds:
    composite dimensions (e.g. kJ/mol/nm**2) need a derived-canonical
    policy decision first and are rejected here (HI-UNT-001)."""
    from hamiltonianir.errors import UnitError
    from hamiltonianir.units.registry import dimension_key
    for kind, unit in CANONICAL_UNITS.items():
        if dimension_key(unit) == dim_key:
            return unit
    raise UnitError(
        f"no canonical unit for dimension {dim_key!r}; admission v0.1 "
        "accepts only the six canonical kinds (nm, kJ/mol, e, u, ps, K)",
        code="HI-UNT-001")
