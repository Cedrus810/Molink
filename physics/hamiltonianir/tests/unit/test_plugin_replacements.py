"""check_replacement (plugins/replacements.py, 2026-12-22)."""
from types import SimpleNamespace

from hamiltonianir.plugins import check_replacement


def test_replacement_must_be_declared():
    m = {"name": "m", "physics": {"displaces": ["NonbondedForce"]}}
    assert check_replacement("NonbondedForce", m) == []
    for bad in ({"name": "m"}, {"name": "m", "physics": {"displaces": []}}, {"name": "m", "physics": {"displaces": "NonbondedForce"}}, m):
        target = "HarmonicBondForce" if bad is m else "NonbondedForce"
        (f,) = check_replacement(target, bad)
        assert (f.code, f.status) == ("HI-PLG-003", "fail") and target in f.message


def test_admitted_declaration_must_agree():
    m = {"name": "m", "physics": {"displaces": ["NonbondedForce"]}}
    assert check_replacement("NonbondedForce", m, SimpleNamespace(displaces_terms=("lj",))) == []
    (f,) = check_replacement("NonbondedForce", m, SimpleNamespace(displaces_terms=()))
    assert "added term" in f.message
