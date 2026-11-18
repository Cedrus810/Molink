"""Golden-value tests for operators and the reference interpreter.

Every expected number below is hand-computed from the closed-form
expressions in docs/semantics.md §1 (sources noted per test).
"""

import numpy as np
import pytest

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.errors import (
    EvaluationError,
    SemanticsError,
    UnitError,
)
from hamiltonianir.hir import PhysicalSystem, parse_doc
from hamiltonianir.operators import all_operators, get_operator
from hamiltonianir.hir.schema import SUPPORTED_OPERATORS


def sys_doc(boundary="vacuum", charges=(0.0, 0.0), extra_terms=(),
            extra_params=(), extra_lambdas=(), bonds=(("A", "B"),)):
    return {
        "schema_version": "0.1",
        "name": "golden",
        "particles": [
            {"id": "A", "species": "X", "mass": [10.0, "u"],
             "charge": [charges[0], "e"]},
            {"id": "B", "species": "Y", "mass": [12.0, "u"],
             "charge": [charges[1], "e"]},
        ],
        "parameters": [
            {"name": "k", "value": [1000.0, "kJ/mol/nm**2"]},
            {"name": "r0", "value": [0.2, "nm"]},
            {"name": "s", "value": [0.3, "nm"]},
            {"name": "e", "value": [0.1, "kJ/mol"]},
            *extra_params,
        ],
        "topology": {"bonds": [{"a": a, "b": b} for a, b in bonds]},
        "boundary": ({"type": "vacuum"} if boundary == "vacuum" else
                     {"type": "periodic",
                      "box_lengths": [[boundary] * 1 and [float(boundary), "nm"]] * 3}),
        "energy_terms": [
            {"name": "bond", "operator": "harmonic_bond",
             "selection": {"kind": "topology_bonds"},
             "parameter_refs": ["k", "r0"]},
            *extra_terms,
        ],
        "lambda_parameters": [*extra_lambdas],
    }


def interpreter_for(doc_dict):
    return NumPyReferenceInterpreter(PhysicalSystem.from_doc(parse_doc(doc_dict)))


def test_registry_matches_schema_lock():
    assert frozenset(all_operators()) == SUPPORTED_OPERATORS


def test_harmonic_bond_golden():
    # hand: r = 0.3 nm, U = 1000 * (0.3-0.2)^2 = 10 kJ/mol
    # dU/dr = 2k(r-r0) = 200; F_A = +200 x (attraction), F_B = -200 x
    itp = interpreter_for(sys_doc())
    rep = itp.evaluate(np.array([[0.0, 0, 0], [0.3, 0, 0]]))
    assert rep.term("bond").energy == pytest.approx(10.0, rel=1e-15)
    assert rep.forces[0] == pytest.approx([200.0, 0, 0], rel=1e-12, abs=1e-12)
    assert rep.forces[1] == pytest.approx([-200.0, 0, 0], rel=1e-12, abs=1e-12)
    assert rep.total_energy == pytest.approx(10.0, rel=1e-15)


def test_lj_at_sigma_zero_crossing_and_at_minimum():
    # at r = sigma: U = 0; at r = 2^(1/6) sigma: U = -epsilon, F = 0
    lj_term = {"name": "lj", "operator": "lennard_jones",
               "selection": {"kind": "all_pairs"},
               "parameter_refs": ["s", "e"]}
    itp = interpreter_for(sys_doc(extra_terms=[lj_term]))

    rep = itp.evaluate(np.array([[0.0, 0, 0], [0.3, 0, 0]]))
    assert rep.term("lj").energy == pytest.approx(0.0, abs=1e-14)

    r_min = 0.3 * 2.0 ** (1.0 / 6.0)
    rep = itp.evaluate(np.array([[0.0, 0, 0], [r_min, 0, 0]]))
    assert rep.term("lj").energy == pytest.approx(-0.1, rel=1e-13)
    assert np.max(np.abs(rep.term("lj").forces)) < 1e-8


def test_coulomb_golden():
    # hand: q = +1e / -1e at r = 1 nm:
    # U = 138.93545764438198 * (-1) / 1 = -138.93545764438198 kJ/mol
    # dU/dr = -k q1 q2 / r^2 = +138.93545764438198 -> F_A = +k toward B
    coul = {"name": "coul", "operator": "coulomb_direct",
            "selection": {"kind": "all_pairs"},
            "parameter_refs": []}
    itp = interpreter_for(sys_doc(charges=(1.0, -1.0), extra_terms=[coul]))
    rep = itp.evaluate(np.array([[0.0, 0, 0], [1.0, 0, 0]]))
    assert rep.term("coul").energy == pytest.approx(-138.93545764438198, rel=1e-13)
    assert rep.term("coul").forces[0] == pytest.approx(
        [138.93545764438198, 0, 0], rel=1e-12)
    assert rep.term("coul").forces[1] == pytest.approx(
        [-138.93545764438198, 0, 0], rel=1e-12)


def test_pbc_minimum_image():
    # box 2.5 nm; A at x=0.1, B at x=2.4: min-image distance 0.2 nm
    # hand: U = 4*0.1*(1.5^12 - 1.5^6) = 47.34228515625
    lj_term = {"name": "lj", "operator": "lennard_jones",
               "selection": {"kind": "all_pairs"},
               "parameter_refs": ["s", "e"]}
    doc = sys_doc(boundary=2.5, extra_terms=[lj_term])
    doc["semantics"] = {"periodicity": "orthorhombic_min_image"}
    itp = interpreter_for(doc)
    rep = itp.evaluate(np.array([[0.1, 1.0, 1.0], [2.4, 1.0, 1.0]]))
    assert rep.term("lj").energy == pytest.approx(47.34228515625, rel=1e-13)


def test_translation_invariance_vacuum():
    lj_term = {"name": "lj", "operator": "lennard_jones",
               "selection": {"kind": "all_pairs"},
               "parameter_refs": ["s", "e"]}
    itp = interpreter_for(sys_doc(charges=(0.5, -0.5), extra_terms=[lj_term]))
    pos = np.array([[0.0, 0, 0], [0.33, 0.07, -0.11]])
    shift = np.array([0.7, -0.3, 0.11])
    r1 = itp.evaluate(pos)
    r2 = itp.evaluate(pos + shift)
    assert r2.total_energy == pytest.approx(r1.total_energy, rel=1e-10, abs=1e-12)
    assert r2.forces == pytest.approx(r1.forces, rel=1e-8, abs=1e-10)


def test_lambda_interpolation_golden():
    # endpoint A: k=1000 (U=10, F=+200); endpoint B: k=2000 (U=20, F=+400)
    # lambda=0.25: U = 0.75*10+0.25*20 = 12.5; F = 250; dU/dl = 10
    doc = sys_doc(
        extra_params=[{"name": "k2", "value": [2000.0, "kJ/mol/nm**2"]}],
        extra_terms=[{
            "name": "bond2", "operator": "harmonic_bond",
            "selection": {"kind": "pair_list", "pairs": [["B", "A"]]},
            "lambda_scaling": {"lambda_name": "q",
                               "endpoints_a": ["k", "r0"],
                               "endpoints_b": ["k2", "r0"]},
        }],
        extra_lambdas=[{"name": "q"}],
        bonds=(),  # keep the plain bond term out: use pair_list for lambda term only
    )
    doc["energy_terms"] = [doc["energy_terms"][1]]  # drop the plain bond
    itp = interpreter_for(doc)
    pos = np.array([[0.0, 0, 0], [0.3, 0, 0]])
    rep = itp.evaluate(pos, lambdas={"q": 0.25})
    t = rep.term("bond2")
    assert t.energy == pytest.approx(12.5, rel=1e-14)
    assert t.dudlambda == pytest.approx(10.0, rel=1e-14)
    assert rep.forces[0] == pytest.approx([250.0, 0, 0], rel=1e-12)

    # endpoints reproduce pure states
    rep0 = itp.evaluate(pos, lambdas={"q": 0.0})
    rep1 = itp.evaluate(pos, lambdas={"q": 1.0})
    assert rep0.term("bond2").energy == pytest.approx(10.0)
    assert rep1.term("bond2").energy == pytest.approx(20.0)


def test_energy_decomposition_bitwise():
    lj_term = {"name": "lj", "operator": "lennard_jones",
               "selection": {"kind": "all_pairs"},
               "parameter_refs": ["s", "e"]}
    itp = interpreter_for(sys_doc(charges=(0.5, -0.5), extra_terms=[lj_term]))
    pos = np.array([[0.0, 0, 0], [0.4, 0.1, 0.05]])
    rep = itp.evaluate(pos)
    # identical accumulation order -> bitwise equality, not just approx
    total = 0.0
    forces = np.zeros_like(pos)
    for t in rep.terms:
        total = total + t.energy
        forces = forces + t.forces
    assert rep.total_energy == total
    assert np.array_equal(rep.forces, forces)


def test_exclusions_drop_pairs():
    # 3 particles, LJ all_pairs excluding (A,B): only (A,C) and (B,C) count
    doc = {
        "schema_version": "0.1",
        "name": "excl",
        "particles": [
            {"id": "A", "species": "X", "mass": [1, "u"], "charge": [0, "e"]},
            {"id": "B", "species": "X", "mass": [1, "u"], "charge": [0, "e"]},
            {"id": "C", "species": "X", "mass": [1, "u"], "charge": [0, "e"]},
        ],
        "parameters": [{"name": "s", "value": [0.3, "nm"]},
                       {"name": "e", "value": [0.1, "kJ/mol"]}],
        "topology": {},
        "boundary": {"type": "vacuum"},
        "energy_terms": [{
            "name": "lj", "operator": "lennard_jones",
            "selection": {"kind": "all_pairs", "exclude": [["B", "A"]]},
            "parameter_refs": ["s", "e"]}],
    }
    itp = interpreter_for(doc)
    pos = np.array([[0.0, 0, 0], [0.05, 0, 0], [0.3, 0, 0]])
    rep = itp.evaluate(pos)
    # hand: pair (A,B) at r=0.05 would dominate (huge); pair (A,C) at 0.3: U=0;
    # pair (B,C) at 0.25: U = 0.4*((1.2)^12-(1.2)^6) = 0.4*(8.9161-2.985984)
    u_bc = 0.4 * (1.2 ** 12 - 1.2 ** 6)
    assert rep.term("lj").energy == pytest.approx(0.0 + u_bc, rel=1e-12)


def test_singularity_raises():
    lj_term = {"name": "lj", "operator": "lennard_jones",
               "selection": {"kind": "all_pairs"},
               "parameter_refs": ["s", "e"]}
    itp = interpreter_for(sys_doc(extra_terms=[lj_term]))
    with pytest.raises(EvaluationError) as ei:
        itp.evaluate(np.array([[0.1, 0, 0], [0.1, 0, 0]]))
    assert ei.value.code == "HI-EVL-002"


def test_zero_pair_selection_rejected():
    doc = sys_doc()
    doc["energy_terms"][0]["selection"] = {
        "kind": "all_pairs", "exclude": [["A", "B"]]}
    with pytest.raises(SemanticsError) as ei:
        interpreter_for(doc)
    assert ei.value.code == "HI-SEM-001"


def test_binding_dimension_mismatch():
    doc = sys_doc()
    doc["parameters"][0] = {"name": "k", "value": [1000.0, "kJ/mol"]}
    with pytest.raises(UnitError) as ei:
        interpreter_for(doc)
    assert ei.value.code == "HI-UNT-001"


def test_binding_arity_mismatch():
    doc = sys_doc()
    doc["energy_terms"][0]["parameter_refs"] = ["k"]
    with pytest.raises(SemanticsError) as ei:
        interpreter_for(doc)
    assert ei.value.code == "HI-SEM-001"


def test_positions_validation():
    itp = interpreter_for(sys_doc())
    with pytest.raises(EvaluationError) as ei:
        itp.evaluate(np.zeros((3, 3)))
    assert ei.value.code == "HI-EVL-001"
    with pytest.raises(EvaluationError) as ei:
        itp.evaluate(np.array([[np.nan, 0, 0], [0.3, 0, 0]]))
    assert ei.value.code == "HI-EVL-001"


def test_lambda_validation():
    doc = sys_doc(
        extra_terms=[{
            "name": "bond2", "operator": "harmonic_bond",
            "selection": {"kind": "pair_list", "pairs": [["A", "B"]]},
            "lambda_scaling": {"lambda_name": "q",
                               "endpoints_a": ["k", "r0"],
                               "endpoints_b": ["k", "r0"]},
        }],
        extra_lambdas=[{"name": "q"}],
    )
    doc["energy_terms"] = [doc["energy_terms"][1]]
    itp = interpreter_for(doc)
    pos = np.array([[0.0, 0, 0], [0.3, 0, 0]])
    with pytest.raises(SemanticsError) as ei:
        itp.evaluate(pos)  # lambda not provided
    assert ei.value.code == "HI-SEM-003"
    with pytest.raises(SemanticsError) as ei:
        itp.evaluate(pos, lambdas={"q": 1.5})
    assert ei.value.code == "HI-SEM-003"
    with pytest.raises(SemanticsError) as ei:
        itp.evaluate(pos, lambdas={"q": 0.5, "zzz": 0.1})
    assert ei.value.code == "HI-SEM-001"


def test_operator_contract_metadata_present():
    for name, op in all_operators().items():
        assert op.expression, name
        assert op.differentiability, name
        assert op.assumptions, name
        assert op.allowed_selections, name
    assert get_operator("harmonic_bond").param_contract[0].unit == "kJ/mol/nm**2"
