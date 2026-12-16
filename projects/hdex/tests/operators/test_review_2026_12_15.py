"""Regression tests for the review of 2026-12-15 (pasted by the user): counterexamples the first test set missed.

1. several forces of the same class whose terms share a channel (reviewer: k = 100 and 500, 0.1 nm -> Phi = 3, got 1)
2. NonbondedForce with includeDirectSpace = False must be rejected at decomposition (cached Phi disagreed with the
   four-energy Delta, even in sign)
"""

from __future__ import annotations

import numpy as np
import openmm
import openmm.unit as u
import pytest

from hdex.errors import CapabilityError
from hdex.ir.channels import ChannelKey as K
from hdex.ir.channels import ChannelKind as CK
from hdex.ir.decompose import decompose_system
from hdex.ir.groups import GroupMap
from hdex.operators.auxiliary import AuxiliaryState, FeasibleDomain, build_auxiliary_system
from hdex.operators.reference import ReferenceChannelEvaluator, original_energy_forces
from test_reference import assert_restores


def _two_bond_forces():
    """Reviewer's case: two HarmonicBondForces (k = 100, 500), each bond stretched by 0.1 nm, plus a zero-charge PME."""
    s = openmm.System()
    for _ in range(4):
        s.addParticle(12.0)
    L = 3.0
    s.setDefaultPeriodicBoxVectors(openmm.Vec3(L, 0, 0), openmm.Vec3(0, L, 0), openmm.Vec3(0, 0, L))
    f1 = openmm.HarmonicBondForce()
    f1.addBond(0, 1, 0.1, 100.0)
    f2 = openmm.HarmonicBondForce()
    f2.addBond(2, 3, 0.1, 500.0)
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    nb.setCutoffDistance(1.0)
    for _ in range(4):
        nb.addParticle(0.0, 0.3, 0.0)
    nb.addException(0, 1, 0.0, 0.3, 0.0)
    nb.addException(2, 3, 0.0, 0.3, 0.0)
    for f in (f1, f2, nb):
        s.addForce(f)
    x = np.array([[0.5, 0.5, 0.5], [0.7, 0.5, 0.5], [1.5, 1.5, 1.5], [1.7, 1.5, 1.5]])
    return s, x, np.diag([L, L, L])


def test_two_bond_forces_one_channel():
    s, x, box = _two_bond_forces()
    g = GroupMap(("A",), np.zeros(4, dtype=np.int32))
    d = decompose_system(s, g)
    key = K(CK.BOND, ("A",))
    cv = ReferenceChannelEvaluator(s, d).evaluate(x, box)
    assert abs(cv.of(key)[0] - 3.0) <= 1e-12
    assert np.all(np.isfinite(cv.energy))  # all epsilon = 0: LJ_DISP must be 0, not 0/0
    aux = build_auxiliary_system(s, d, [key], FeasibleDomain([-0.9], [1.0]))
    c = openmm.Context(aux.system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    c.setPeriodicBoxVectors(*[openmm.Vec3(*r) for r in box])
    c.setPositions(x * u.nanometer)
    aux.set_state(c, AuxiliaryState(0, [-0.5]))
    assert abs(aux.phi(c)[0] - 3.0) <= 1e-12
    e = c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    e0, _ = original_energy_forces(s, x, box)
    assert abs(e - (e0 - 1.5)) <= 1e-9


def _split(system):
    """Copy of ``system`` with every HarmonicBond / HarmonicAngle / PeriodicTorsion force split into two forces
    (even terms, odd terms), so most channels draw terms from two forces of the same class."""
    src = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))
    out = openmm.System()
    for i in range(src.getNumParticles()):
        out.addParticle(src.getParticleMass(i))
    out.setDefaultPeriodicBoxVectors(*src.getDefaultPeriodicBoxVectors())
    for i in range(src.getNumConstraints()):
        out.addConstraint(*src.getConstraintParameters(i))
    for f in src.getForces():
        name = type(f).__name__
        if name == "HarmonicBondForce":
            parts = [openmm.HarmonicBondForce(), openmm.HarmonicBondForce()]
            for i in range(f.getNumBonds()):
                parts[i % 2].addBond(*f.getBondParameters(i))
        elif name == "HarmonicAngleForce":
            parts = [openmm.HarmonicAngleForce(), openmm.HarmonicAngleForce()]
            for i in range(f.getNumAngles()):
                parts[i % 2].addAngle(*f.getAngleParameters(i))
        elif name == "PeriodicTorsionForce":
            parts = [openmm.PeriodicTorsionForce(), openmm.PeriodicTorsionForce()]
            for i in range(f.getNumTorsions()):
                parts[i % 2].addTorsion(*f.getTorsionParameters(i))
        else:
            parts = [openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(f))]
        for p in parts:
            out.addForce(p)
    return out


def test_split_forces_restore_and_aux(ala2):
    s = _split(ala2.system)
    g = GroupMap.from_selections(ala2.topology, residues={"P": [0, 2], "L": [1]}, rest="W")
    d = decompose_system(s, g)
    assert d.audit().ok
    cv = ReferenceChannelEvaluator(s, d).evaluate(ala2.positions, ala2.box)
    e0, f0 = original_energy_forces(s, ala2.positions, ala2.box)
    assert_restores(cv, e0, f0)
    active = [k for k in d.registry if k.kind in (CK.BOND, CK.ANGLE, CK.TORSION)]
    n = len(active)
    aux = build_auxiliary_system(s, d, active, FeasibleDomain(np.full(n, -0.9), np.full(n, 1.0)))
    c = openmm.Context(aux.system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    c.setPeriodicBoxVectors(*[openmm.Vec3(*r) for r in ala2.box])
    c.setPositions(ala2.positions * u.nanometer)
    aux.set_state(c, AuxiliaryState(0, np.zeros(n)))
    phi = aux.phi(c)
    ref = np.array([cv.of(k)[0] for k in aux.active])
    np.testing.assert_allclose(phi, ref, rtol=1e-11, atol=1e-9)


def test_include_direct_space_false_rejected(ala2):
    s = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(ala2.system))
    [f for f in s.getForces() if isinstance(f, openmm.NonbondedForce)][0].setIncludeDirectSpace(False)
    g = GroupMap.from_selections(ala2.topology, residues={"P": [0, 2], "L": [1]}, rest="W")
    with pytest.raises(CapabilityError, match="includeDirectSpace"):
        decompose_system(s, g)
