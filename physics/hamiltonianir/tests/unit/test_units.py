import math

import pytest

from hamiltonianir.errors import UnitError
from hamiltonianir.units import (
    assert_canonical_kind,
    assert_compatible,
    convert,
    dimension_key,
    to_canonical,
)

# Expected values are exact definitions (kcal == 4.184 kJ exactly) or CODATA
# 2018 values with the stated tolerance.


def test_kcal_mol_to_kj_mol_exact():
    assert convert(1.0, "kcal/mol", "kJ/mol") == pytest.approx(4.184, rel=1e-15)
    assert convert(4.184, "kJ/mol", "kcal/mol") == pytest.approx(1.0, rel=1e-15)


def test_angstrom_to_nm():
    assert convert(1.0, "angstrom", "nm") == pytest.approx(0.1, rel=1e-15)
    assert to_canonical(3.345, "angstrom", "length") == pytest.approx(0.3345)


def test_charge_aliases_and_coulomb():
    assert convert(1.0, "e", "elementary_charge") == pytest.approx(1.0)
    # CODATA 2018 exact definition of the elementary charge
    assert convert(1.0, "e", "coulomb") == pytest.approx(1.602176634e-19, rel=1e-12)


def test_mass_aliases():
    assert convert(1.0, "u", "dalton") == pytest.approx(1.0)
    assert convert(1.0, "amu", "dalton") == pytest.approx(1.0)
    # CODATA 2018 dalton in kg
    assert convert(1.0, "u", "kg") == pytest.approx(1.66053906660e-27, rel=1e-9)


def test_canonical_roundtrip_identity():
    for value, unit, kind in [(0.33, "nm", "length"), (1.5, "kJ/mol", "energy"),
                              (-0.8, "e", "charge"), (39.9, "u", "mass")]:
        assert to_canonical(value, unit, kind) == value


def test_dimension_mismatch_rejected():
    with pytest.raises(UnitError) as ei:
        assert_compatible("nm", "kJ/mol", what="test")
    assert ei.value.code == "HI-UNT-001"
    with pytest.raises(UnitError) as ei:
        assert_canonical_kind("kJ/mol", "charge", what="test")
    assert ei.value.code == "HI-UNT-001"


def test_unparseable_unit_rejected():
    with pytest.raises(UnitError) as ei:
        dimension_key("bananas")
    assert ei.value.code == "HI-UNT-002"
    with pytest.raises(UnitError) as ei:
        dimension_key("")
    assert ei.value.code == "HI-UNT-002"


def test_inconvertible_units_rejected():
    with pytest.raises(UnitError) as ei:
        convert(1.0, "kJ/mol", "nm")
    assert ei.value.code == "HI-UNT-001"


def test_per_mol_dimension_distinguishes_bare_energy():
    # kJ must NOT be dimensionally kJ/mol: molar energy carries [substance]
    assert dimension_key("kJ") != dimension_key("kJ/mol")
    assert dimension_key("kcal/mol") == dimension_key("kJ/mol")
    assert dimension_key("kJ/mol/nm**2") != dimension_key("kJ/mol")
