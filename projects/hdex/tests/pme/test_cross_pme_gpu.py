"""Task 4b (M2): GPU Cross-PME module vs the Task 2 polarization identity on OpenMM Reference (same PME parameters).

Thresholds (tolerance/POLICY.md "Cross-PME GPU"; measured on a 2080 Ti, mixed, experiments/2026-12-15_task4b_gpu/):
  Phi: |dPhi| <= 1e-5 |X|       (measured <= 2.9e-7 relative; defects >= 0.05 relative)
  F  : max|dF| <= 1e-5 max|F|   (measured <= 1.4e-6 relative; defects >= 0.4 relative)
  FD : |FD - F.v| <= 0.05 kJ/mol/nm at h = 3e-3 nm (measured 6.6e-3)
Skipped when there is no CUDA platform or the module is not built (environment, not a test outcome).
"""

from __future__ import annotations

import os

import numpy as np
import openmm
import openmm.unit as u
import pytest

from conftest import water_ion_atoms
from hdex.ir.channels import ChannelKey as K
from hdex.ir.channels import ChannelKind as CK
from hdex.ir.decompose import decompose_system
from hdex.ir.groups import GroupMap
from hdex.operators.auxiliary import AuxiliaryState, FeasibleDomain, build_auxiliary_system
from hdex.pme.cross_pme import DEFAULT_LIB
from hdex.pme.polarization import elec_block_reference
from synth import TRICLINIC, make_synthetic


def _cuda_ok():
    try:
        openmm.Platform.getPlatformByName("CUDA")
    except Exception:
        return False
    return os.path.isfile(os.environ.get("HDEX_CROSS_PME_LIB", DEFAULT_LIB))


pytestmark = pytest.mark.skipif(not _cuda_ok(), reason="needs the CUDA platform and build/cross_pme/libhdex_cross_pme.so")

KEY = K(CK.ELEC, ("P", "L"))
REL_PHI = 1e-5
REL_F = 1e-5


def groups_for(ts):
    if ts.name == "ala2":
        return GroupMap.from_selections(ts.topology, residues={"P": [0, 2], "L": [1]}, rest="W")
    return GroupMap.from_selections(
        ts.topology, residues={"P": [10, 11, 12, 40, 41], "L": [13, 14, 39, 42]}, selections={"W": water_ion_atoms(ts.topology)}
    )


def build(system, g, defect=0):
    d = decompose_system(system, g)
    return build_auxiliary_system(system, d, [KEY], FeasibleDomain([-0.9], [1.0]), cross_pme=True, _cross_defect=defect)


def gpu_context(aux, x, box):
    c = openmm.Context(aux.system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("CUDA"),
                       {"Precision": "mixed"})
    c.setPeriodicBoxVectors(*[openmm.Vec3(*r) for r in np.asarray(box)])
    c.setPositions(np.asarray(x) * u.nanometer)
    return c


def module_phi_forces(aux, c, theta=-0.5):
    aux.set_state(c, AuxiliaryState(0, [theta]))
    phi = aux.phi(c)[0]
    st = c.getState(getForces=True, groups={aux._cross_info[KEY][2]})
    return phi, np.asarray(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)) / theta


def assert_close(phi, f, x_ref, f_ref):
    assert abs(phi - x_ref) <= REL_PHI * abs(x_ref), (phi, x_ref)
    assert np.abs(f - f_ref).max() <= REL_F * np.abs(f_ref).max(), np.abs(f - f_ref).max()


@pytest.mark.parametrize("name,n_frames", [("ala2", 3), ("dhfr", 1)])
def test_matches_reference(name, n_frames, request):
    ts = request.getfixturevalue(name)
    g = groups_for(ts)
    aux = build(ts.system, g)
    rng = np.random.default_rng(0)
    for fr in range(n_frames):
        x = ts.positions + (rng.normal(0, 0.003, ts.positions.shape) if fr else 0.0)
        x_ref, f_ref = elec_block_reference(ts.system, g, "P", "L", x, ts.box, pme_params=aux.pme_params)
        phi, f = module_phi_forces(aux, gpu_context(aux, x, ts.box))
        assert_close(phi, f, x_ref, f_ref)


@pytest.mark.parametrize("periodic_exc", [False, True], ids=["excl_raw", "excl_periodic"])
@pytest.mark.parametrize("triclinic", [False, True], ids=["cubic", "triclinic"])
def test_synthetic_non_neutral(periodic_exc, triclinic):
    """Non-neutral P (+1), L (-1); excluded pairs span the box, so both exceptionsUsePeriodic settings differ
    (OpenMM default False = raw displacement; review 2026-12-15); a skewed reduced triclinic box."""
    s, x, box, ag, _ = make_synthetic(q_p=1.0, q_l=-1.0, tol=5e-4, box=TRICLINIC if triclinic else None)
    s.getForce(0).setExceptionsUsePeriodicBoundaryConditions(periodic_exc)
    g = GroupMap(("P", "L", "R"), ag)
    aux = build(s, g)
    x_ref, f_ref = elec_block_reference(s, g, "P", "L", x, box, pme_params=aux.pme_params)
    phi, f = module_phi_forces(aux, gpu_context(aux, x, box))
    assert_close(phi, f, x_ref, f_ref)
    if not triclinic and not periodic_exc:
        aux4 = build(s, g, defect=4)  # no background
        phi4, _ = module_phi_forces(aux4, gpu_context(aux4, x, box))
        assert abs(phi4 - x_ref) > REL_PHI * abs(x_ref)  # measured 2.34 = -C pi Q_P Q_L / (V alpha^2)


def test_force_group_not_shared(ala2):
    """The original System already uses group 31: the module must get a free group, Phi must not mix them in."""
    s = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(ala2.system))
    for f in s.getForces():
        if isinstance(f, openmm.HarmonicBondForce):
            f.setForceGroup(31)
    g = groups_for(ala2)
    aux = build(s, g)
    assert aux._cross_info[KEY][2] not in {f.getForceGroup() for f in s.getForces()}
    x_ref, f_ref = elec_block_reference(s, g, "P", "L", ala2.positions, ala2.box, pme_params=aux.pme_params)
    phi, f = module_phi_forces(aux, gpu_context(aux, ala2.positions, ala2.box))
    assert_close(phi, f, x_ref, f_ref)


def test_theta_zero_adds_nothing(ala2):
    g = groups_for(ala2)
    aux = build(ala2.system, g)
    c = gpu_context(aux, ala2.positions, ala2.box)
    aux.set_state(c, AuxiliaryState(0, [0.0]))
    st = c.getState(getEnergy=True, getForces=True, groups={aux._cross_info[KEY][2]})
    assert st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) == 0.0
    assert np.all(st.getForces(asNumpy=True)._value == 0.0)
    # whole aux System at theta = 0 vs the original with the same (pinned) PME parameters
    orig = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(ala2.system))
    nb = [f for f in orig.getForces() if isinstance(f, openmm.NonbondedForce)][0]
    nb.setPMEParameters(*aux.pme_params)
    c0 = gpu_context(type("A", (), {"system": orig})(), ala2.positions, ala2.box)
    s0 = c0.getState(getEnergy=True, getForces=True)
    s1 = c.getState(getEnergy=True, getForces=True)
    e0, e1 = s0.getPotentialEnergy()._value, s1.getPotentialEnergy()._value
    f0, f1 = s0.getForces(asNumpy=True)._value, s1.getForces(asNumpy=True)._value
    # mixed precision: the two Contexts differ at float32 level (measured 3e-7 relative in force); REL_F as above
    assert abs(e1 - e0) <= REL_PHI * abs(e0)
    assert np.abs(f1 - f0).max() <= REL_F * np.abs(f0).max()


@pytest.mark.parametrize("defect", [1, 2, 3], ids=["phi_swapped", "no_real_space", "no_exclusion_correction"])
def test_defects_detected(ala2, defect):
    g = groups_for(ala2)
    aux = build(ala2.system, g, defect=defect)
    x_ref, f_ref = elec_block_reference(ala2.system, g, "P", "L", ala2.positions, ala2.box, pme_params=aux.pme_params)
    phi, f = module_phi_forces(aux, gpu_context(aux, ala2.positions, ala2.box))
    with pytest.raises(AssertionError):
        assert_close(phi, f, x_ref, f_ref)


def test_finite_difference(ala2):
    """P-L pairs of ala2 are all far inside the cutoff, so no pair crosses it for h = 3e-3 nm."""
    g = groups_for(ala2)
    aux = build(ala2.system, g)
    c = gpu_context(aux, ala2.positions, ala2.box)
    aux.set_state(c, AuxiliaryState(0, [1.0]))
    F = np.asarray(c.getState(getForces=True, groups={aux._cross_info[KEY][2]}).getForces(asNumpy=True)._value)
    pl = np.concatenate([g.atoms("P"), g.atoms("L")])
    d = ala2.positions[g.atoms("P")][:, None, :] - ala2.positions[g.atoms("L")][None, :, :]
    assert np.linalg.norm(d, axis=-1).max() < 0.9 - 0.1  # all P-L pairs well inside the cutoff
    rng = np.random.default_rng(3)
    h = 3e-3
    for _ in range(4):
        v = np.zeros_like(ala2.positions)
        v[pl] = rng.normal(size=(pl.size, 3))
        v /= np.linalg.norm(v)
        es = []
        for sgn in (1, -1):
            c.setPositions((ala2.positions + sgn * h * v) * u.nanometer)
            es.append(aux.phi(c)[0])
        fd = -(es[0] - es[1]) / (2 * h)
        assert abs(fd - float(np.sum(F * v))) <= 0.05, (fd, float(np.sum(F * v)))
