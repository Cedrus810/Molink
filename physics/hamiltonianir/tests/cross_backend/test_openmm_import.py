"""ADR-005: importing an OpenMM System as a schema-v0.2 host system.

Covers the ADR verification plan: per-force parity vs OpenMM Reference
(import_parity_v1), the declared Coulomb constant, an independent scalar
oracle, FD forces, injected defects that parity must catch, and refusals.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

openmm = pytest.importorskip("openmm")

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter  # noqa: E402
from hamiltonianir.derivatives import fd_gradient, scaled_residual  # noqa: E402
from hamiltonianir.errors import (  # noqa: E402
    SemanticsError,
    UnsupportedFeatureError,
)
from hamiltonianir.hir import PhysicalSystem, parse_doc  # noqa: E402
from hamiltonianir.importers.openmm_system import (  # noqa: E402
    from_openmm,
    import_openmm_system,
    openmm_coulomb_constant,
)
from hamiltonianir.passes.framework import system_fingerprint  # noqa: E402
from tests.openmm_synthetic import (  # noqa: E402
    TERM_FOR_FORCE,
    openmm_reference_terms,
    synthetic_system,
)
from tests.oracle_tables import oracle_term_energies  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
S4 = ROOT / "tests/corpus/external/jaxpbsa_s4"
POLICY = json.loads(
    (ROOT / "tolerance_policies/import_parity_v1.json").read_text())
FD_POLICY = json.loads(
    (ROOT / "tolerance_policies/force_fd_v1.json").read_text())


def _itp(doc):
    return NumPyReferenceInterpreter(PhysicalSystem.from_doc(parse_doc(doc)))


def _residuals(system_omm, doc, pos):
    """{force: (energy_res, force_res)} imported model vs OpenMM Reference."""
    ref = openmm_reference_terms(system_omm, pos)
    rep = _itp(doc).evaluate(pos)
    out = {}
    for force, term in TERM_FOR_FORCE.items():
        if force in ref:
            e_ref, f_ref = ref[force]
            t = rep.term(term)
            out[force] = (
                abs(e_ref - t.energy) / max(abs(e_ref), 1.0),
                float(np.max(np.abs(f_ref - t.forces))
                      / max(np.max(np.abs(f_ref)), 1.0)))
    return out


def _assert_parity(res):
    for force, (e, f) in res.items():
        assert e < POLICY["energy_threshold"], (force, e)
        assert f < POLICY["force_threshold"], (force, f)


@pytest.fixture(scope="module")
def s4():
    doc, pos, report = import_openmm_system(S4 / "S4_system.xml",
                                            S4 / "S4_complex.cif")
    system = openmm.XmlSerializer.deserialize(
        (S4 / "S4_system.xml").read_text())
    return doc, pos, report, system


@pytest.fixture(scope="module")
def synthetic():
    out = []
    for seed in range(5):
        system, top, pos = synthetic_system(8 + seed, seed)
        doc, pos, _ = from_openmm(system, top, pos, name=f"syn{seed}")
        out.append((system, doc, pos))
    return out


# --- 1. parity vs OpenMM Reference ---------------------------------------

def test_s4_import_report(s4):
    doc, pos, report, _ = s4
    assert report["n_particles"] == 1835 and pos.shape == (1835, 3)
    assert report["n_constraints"] == 907
    assert sorted(t["operator"] for t in doc["energy_terms"]) == sorted(
        ["harmonic_bond_table", "harmonic_angle_table",
         "periodic_torsion_table", "nonbonded_lb_nocutoff"])


def test_s4_parity_per_force(s4):
    doc, pos, _, system = s4
    res = _residuals(system, doc, pos)
    assert set(res) == set(TERM_FOR_FORCE)
    _assert_parity(res)


def test_synthetic_parity_random_torsion_phases(synthetic):
    """Random phases make the energy sensitive to the dihedral sign."""
    for system, doc, pos in synthetic:
        _assert_parity(_residuals(system, doc, pos))


# --- 2. Coulomb constant is declared, not assumed -------------------------

def test_coulomb_constant_declared_from_engine(s4):
    doc = s4[0]
    k_e = {p["name"]: p["value"] for p in doc["parameters"]}[
        "coulomb_constant"]
    assert k_e == [openmm_coulomb_constant(), "kJ*nm/mol/e**2"]
    from hamiltonianir.operators.coulomb import COULOMB_K_KJNM_PER_MOL_E2
    # user decision 2026-11-16: the project constant is CODATA-2018, the
    # same value this OpenMM build uses
    assert k_e[0] == COULOMB_K_KJNM_PER_MOL_E2


# --- 3. independent scalar oracle -----------------------------------------

def test_oracle_matches_synthetic(synthetic):
    for _, doc, pos in synthetic:
        oracle = oracle_term_energies(doc, pos)
        rep = _itp(doc).evaluate(pos)
        for name, e in oracle.items():
            assert rep.term(name).energy == pytest.approx(e, rel=1e-11,
                                                          abs=1e-11), name


def test_oracle_matches_s4_bonded(s4):
    doc, pos, _, _ = s4
    bonded = dict(doc)
    bonded["energy_terms"] = [t for t in doc["energy_terms"]
                              if t["operator"] != "nonbonded_lb_nocutoff"]
    oracle = oracle_term_energies(bonded, pos)
    rep = _itp(bonded).evaluate(pos)
    for name, e in oracle.items():
        assert rep.term(name).energy == pytest.approx(e, rel=1e-11), name


# --- 4. finite-difference forces ------------------------------------------

def test_fd_forces_synthetic(synthetic):
    system, doc, pos = synthetic[0]
    itp = _itp(doc)
    rep = itp.evaluate(pos)
    for term in TERM_FOR_FORCE.values():
        grad = fd_gradient(pos, lambda p, t=term:
                           itp.evaluate(p).term(t).energy)
        assert scaled_residual(-rep.term(term).forces, grad) < \
            FD_POLICY["threshold"], term


# --- 5. injected defects must break parity --------------------------------

def _term(doc, operator):
    return next(t for t in doc["energy_terms"] if t["operator"] == operator)


def test_defect_dropped_exceptions_detected(synthetic):
    system, doc, pos = synthetic[1]
    bad = copy.deepcopy(doc)
    nb = _term(bad, "nonbonded_lb_nocutoff")
    nb["table"]["atoms"], nb["table"]["values"] = [], []
    e, _ = _residuals(system, bad, pos)["NonbondedForce"]
    assert e > POLICY["energy_threshold"]


def test_defect_bond_factor_two_detected(synthetic):
    """The M0 harmonic_bond has no 1/2: forgetting it doubles k."""
    system, doc, pos = synthetic[2]
    bad = copy.deepcopy(doc)
    bonds = _term(bad, "harmonic_bond_table")
    bonds["table"]["values"] = [[2 * k, r0]
                                for k, r0 in bonds["table"]["values"]]
    e, f = _residuals(system, bad, pos)["HarmonicBondForce"]
    assert e > POLICY["energy_threshold"] and f > POLICY["force_threshold"]


def test_defect_torsion_phase_sign_detected(synthetic):
    system, doc, pos = synthetic[3]
    bad = copy.deepcopy(doc)
    tors = _term(bad, "periodic_torsion_table")
    tors["table"]["values"] = [[n, -ph, k]
                               for n, ph, k in tors["table"]["values"]]
    e, _ = _residuals(system, bad, pos)["PeriodicTorsionForce"]
    assert e > POLICY["energy_threshold"]


# --- 6. refusals -----------------------------------------------------------

def _refused(system, top, pos):
    with pytest.raises(UnsupportedFeatureError) as info:
        from_openmm(system, top, pos)
    assert info.value.code == "HI-CAP-001"


def test_refuses_pme():
    system, top, pos = synthetic_system(6, 0)
    nb = next(f for f in system.getForces()
              if isinstance(f, openmm.NonbondedForce))
    nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    _refused(system, top, pos)


def test_refuses_custom_force():
    system, top, pos = synthetic_system(6, 0)
    system.addForce(openmm.CustomBondForce("r"))
    _refused(system, top, pos)


def test_refuses_periodic_box():
    system, top, pos = synthetic_system(6, 0)
    nb = next(f for f in system.getForces()
              if isinstance(f, openmm.NonbondedForce))
    nb.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic)
    _refused(system, top, pos)


def test_refuses_virtual_site():
    system, top, pos = synthetic_system(6, 0)
    system.setVirtualSite(5, openmm.TwoParticleAverageSite(0, 1, 0.5, 0.5))
    _refused(system, top, pos)


def test_refuses_parameter_offsets():
    system, top, pos = synthetic_system(6, 0)
    nb = next(f for f in system.getForces()
              if isinstance(f, openmm.NonbondedForce))
    nb.addGlobalParameter("lam", 1.0)
    nb.addParticleParameterOffset("lam", 0, 0.1, 0.0, 0.0)
    _refused(system, top, pos)


# --- schema / identity / MIR / passes --------------------------------------

def test_table_terms_need_schema_v02(synthetic):
    doc = copy.deepcopy(synthetic[0][1])
    doc["schema_version"] = "0.1"
    with pytest.raises(SemanticsError):
        parse_doc(doc)


def test_table_term_rejects_lambda(synthetic):
    doc = copy.deepcopy(synthetic[0][1])
    t = _term(doc, "harmonic_bond_table")
    t.pop("parameter_refs")
    t["lambda_scaling"] = {"lambda_name": "q", "endpoints_a": [],
                           "endpoints_b": []}
    doc["lambda_parameters"] = [{"name": "q"}]
    with pytest.raises(UnsupportedFeatureError) as info:
        parse_doc(doc)
    assert info.value.code == "HI-CAP-002"


def test_wrong_column_order_rejected_at_binding(synthetic):
    doc = copy.deepcopy(synthetic[0][1])
    t = _term(doc, "harmonic_bond_table")
    t["table"]["columns"] = [["r0", "nm"], ["k", "kJ/mol/nm**2"]]
    with pytest.raises(SemanticsError):
        _itp(doc)


def test_fingerprint_sees_table_entries(synthetic):
    doc = synthetic[0][1]
    fp = system_fingerprint(PhysicalSystem.from_doc(parse_doc(doc)))
    assert fp == system_fingerprint(PhysicalSystem.from_doc(parse_doc(doc)))
    bad = copy.deepcopy(doc)
    vals = _term(bad, "harmonic_bond_table")["table"]["values"]
    vals[0] = [vals[0][0] * 1.0001, vals[0][1]]
    assert system_fingerprint(PhysicalSystem.from_doc(parse_doc(bad))) != fp
    bad2 = copy.deepcopy(doc)
    bad2["particles"][0]["lj_epsilon"] = [
        bad2["particles"][0]["lj_epsilon"][0] * 1.0001, "kJ/mol"]
    assert system_fingerprint(PhysicalSystem.from_doc(parse_doc(bad2))) != fp


def test_mir_executes_table_terms_bitwise(synthetic):
    from hamiltonianir.mir import build_mir, execute_mir
    _, doc, pos = synthetic[0]
    system = PhysicalSystem.from_doc(parse_doc(doc))
    ref = NumPyReferenceInterpreter(system).evaluate(pos)
    out = execute_mir(build_mir(system), pos, None,
                      np.asarray(system.particles.charges_e), {})
    assert out.total_energy == ref.total_energy
    assert np.array_equal(out.forces, ref.forces)


def test_default_passes_keep_table_terms(synthetic):
    from hamiltonianir.passes.framework import default_registry
    _, doc, pos = synthetic[0]
    system = PhysicalSystem.from_doc(parse_doc(doc))
    for result in default_registry().run_pipeline(system, pos, {}):
        assert result.applied, result.refused_reason
    from hamiltonianir.passes.safe import DeadTermEliminationPass
    new, details = DeadTermEliminationPass().apply(system)
    assert details["removed_terms"] == []
    assert len(new.terms) == len(system.terms)


# --- ADR-005 item 7: OpenMM backend on imported systems ---------------------

def test_openmm_backend_on_s4_matches_reference(s4):
    """float64 platform: Reference, all four native forces."""
    from hamiltonianir.backends.openmm import OpenMMBackend
    doc, pos, _, _ = s4
    system = PhysicalSystem.from_doc(parse_doc(doc))
    ref = NumPyReferenceInterpreter(system).evaluate(pos)
    backend = OpenMMBackend(system, platform_name="Reference")
    assert backend.precision_policy == "float64"
    out = backend.evaluate(pos)
    assert [t.name for t in out.terms] == [t.name for t in ref.terms]
    for r, o in zip(ref.terms, out.terms):
        assert abs(r.energy - o.energy) / max(abs(r.energy), 1.0) < \
            POLICY["energy_threshold"], r.name
        assert float(np.max(np.abs(r.forces - o.forces))
                     / max(np.max(np.abs(r.forces)), 1.0)) < \
            POLICY["force_threshold"], r.name


def test_cpu_backend_with_native_nonbonded_declares_mixed(s4):
    """Measured 2026-11-16: OpenMM CPU NonbondedForce is not float64
    (S4 nonbonded rel. energy ~5.6e-7), so the backend must not claim the
    float64 contract. Numeric comparison of mixed backends on systems of
    this size waits for a large-system mixed tolerance policy."""
    from hamiltonianir.backends.openmm import OpenMMBackend
    system = PhysicalSystem.from_doc(parse_doc(s4[0]))
    assert OpenMMBackend(system, platform_name="CPU").precision_policy \
        == "mixed"


def test_openmm_backend_refuses_foreign_coulomb_constant(synthetic):
    from hamiltonianir.backends.openmm import OpenMMBackend
    doc = copy.deepcopy(synthetic[0][1])
    for p in doc["parameters"]:
        if p["name"] == "coulomb_constant":
            # the pre-2026-11-16 project constant
            p["value"] = [138.935456, "kJ*nm/mol/e**2"]
    system = PhysicalSystem.from_doc(parse_doc(doc))
    NumPyReferenceInterpreter(system)  # the reference accepts any k_e
    with pytest.raises(UnsupportedFeatureError) as info:
        OpenMMBackend(system, platform_name="Reference")
    assert info.value.code == "HI-CAP-003"


def test_jax_backend_refuses_table_operators(synthetic):
    pytest.importorskip("jax")
    from hamiltonianir.backends.jax import JAXBackend
    system = PhysicalSystem.from_doc(parse_doc(synthetic[0][1]))
    with pytest.raises(UnsupportedFeatureError) as info:
        JAXBackend(system)
    assert info.value.code == "HI-CAP-004"
