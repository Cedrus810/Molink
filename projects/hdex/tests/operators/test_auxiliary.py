"""Task 3 (M1): auxiliary Hamiltonian with independently scaled channels."""

from __future__ import annotations

import numpy as np
import openmm
import openmm.unit as u
import pytest

from conftest import ptp1b_pocket_residues, water_ion_atoms
from hdex.errors import CapabilityError, DomainError
from hdex.ir.channels import ChannelKey as K
from hdex.ir.channels import ChannelKind as CK
from hdex.ir.decompose import decompose_system
from hdex.ir.groups import GroupMap
from hdex.operators.auxiliary import AuxiliaryState, FeasibleDomain, build_auxiliary_system
from hdex.operators.reference import ReferenceChannelEvaluator, original_energy_forces
from hdex.pme.polarization import find_nonbonded
from test_reference import REL_SUM, _cutoff_margin

_E = u.kilojoule_per_mole
_F = u.kilojoule_per_mole / u.nanometer

ALA2_ACTIVE = [
    K(CK.TORSION, ("P", "L")),
    K(CK.ANGLE, ("L",)),
    K(CK.EXC_LJ, ("P", "L")),
    K(CK.LJ_REP, ("P", "L")),
    K(CK.LJ_ATTR, ("P", "L")),
    K(CK.LJ_ATTR, ("L", "W")),
    K(CK.ELEC, ("L",)),  # rank-1 charge scaling of L; builder adds ELEC[P,L], ELEC[L,W], EXC_ELEC[L], EXC_ELEC[P,L]
]


def ala2_setup(ala2, active=ALA2_ACTIVE):
    g = GroupMap.from_selections(ala2.topology, residues={"P": [0, 2], "L": [1]}, rest="W")
    d = decompose_system(ala2.system, g)
    aux0 = build_auxiliary_system(ala2.system, d, active)
    n = len(aux0.active)
    dom = FeasibleDomain(np.full(n, -0.9), np.full(n, 1.0))
    return g, d, build_auxiliary_system(ala2.system, d, active, dom)


def ctx(system, x, box, platform="Reference"):
    c = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName(platform))
    c.setPeriodicBoxVectors(*[openmm.Vec3(*r) for r in box])
    c.setPositions(x * u.nanometer)
    return c


def ef(c):
    st = c.getState(getEnergy=True, getForces=True)
    return st.getPotentialEnergy().value_in_unit(_E), np.asarray(st.getForces(asNumpy=True).value_in_unit(_F))


def test_completed_active_list(ala2):
    g, d, aux = ala2_setup(ala2)
    names = {str(k) for k in aux.active}
    assert {"ELEC[L]", "ELEC[P,L]", "ELEC[L,W]", "EXC_ELEC[L]", "EXC_ELEC[P,L]"} <= names
    assert "ELEC[P]" not in names and "ELEC[W]" not in names
    assert aux.scaled_groups == ("L",)


def test_theta_zero_is_physical(ala2):
    g, d, aux = ala2_setup(ala2)
    c = ctx(aux.system, ala2.positions, ala2.box)
    aux.set_state(c, AuxiliaryState(0, np.zeros(len(aux.active))))
    e, f = ef(c)
    e0, f0 = original_energy_forces(ala2.system, ala2.positions, ala2.box)
    assert abs(e - e0) <= REL_SUM * 1e2 * abs(e0)  # different term grouping only
    assert np.abs(f - f0).max() <= REL_SUM * 1e2 * np.abs(f0).max()
    # Phi at theta = 0 equals the Task 2 reference channel energies
    phi = aux.phi(c)
    cv = ReferenceChannelEvaluator(ala2.system, d, channels=aux.active).evaluate(ala2.positions, ala2.box)
    ref = np.array([cv.of(k)[0] for k in aux.active])
    np.testing.assert_allclose(phi, ref, rtol=1e-11, atol=REL_SUM * np.abs(cv.energy).sum())


def test_single_channel_changes_only(ala2):
    g, d, aux = ala2_setup(ala2)
    key = K(CK.TORSION, ("P", "L"))  # TORSION[P] is exactly 0 in ala2, so use the P-L torsions
    c = ctx(aux.system, ala2.positions, ala2.box)
    aux.set_state(c, AuxiliaryState(0, np.zeros(len(aux.active))))
    e_0, _ = ef(c)
    phi_0 = aux.phi(c)
    theta = aux.theta_from(values={key: -0.5})
    aux.set_state(c, AuxiliaryState(1, theta))
    e_1, _ = ef(c)
    phi_1 = aux.phi(c)
    cv = ReferenceChannelEvaluator(ala2.system, d, channels=[key]).evaluate(ala2.positions, ala2.box)
    ref = cv.of(key)[0]
    assert abs(ref) > 1.0
    assert abs((e_1 - e_0) - (-0.5 * ref)) <= REL_SUM * 1e2 * abs(e_0)
    np.testing.assert_array_equal(phi_1, phi_0)  # Phi does not depend on theta


def test_theta_finite_difference(ala2):
    """dU/dtheta_alpha = Phi_alpha (U is linear in theta: central difference is exact up to roundoff)."""
    g, d, aux = ala2_setup(ala2)
    c = ctx(aux.system, ala2.positions, ala2.box)
    base = aux.theta_from(elec_scales={"L": 0.9}, values={K(CK.LJ_ATTR, ("P", "L")): 0.2})
    aux.set_state(c, AuxiliaryState(0, base))
    phi = aux.phi(c)
    dt = 1e-3
    for k in aux.active:
        if k.kind in (CK.ELEC, CK.EXC_ELEC):
            continue  # electrostatics move together (rank-1); checked through the scale below
        i = aux.index(k)
        tp, tm = base.copy(), base.copy()
        tp[i] += dt
        tm[i] -= dt
        aux.set_state(c, AuxiliaryState(1, tp))
        ep = ef(c)[0]
        aux.set_state(c, AuxiliaryState(2, tm))
        em = ef(c)[0]
        fd = (ep - em) / (2 * dt)
        assert abs(fd - phi[i]) <= REL_SUM * abs(ep) / dt + 1e-9 * abs(phi[i]), (str(k), fd, phi[i])
    # rank-1 electrostatics: dU/ds = sum_alpha Phi_alpha dtheta_alpha/ds
    s, ds = 0.9, 1e-4
    es = []
    for sv in (s + ds, s - ds):
        t = base.copy()
        t_new = aux.theta_from(elec_scales={"L": sv})
        for k in aux.active:
            if k.kind in (CK.ELEC, CK.EXC_ELEC):
                t[aux.index(k)] = t_new[aux.index(k)]
        aux.set_state(c, AuxiliaryState(3, t))
        es.append(ef(c)[0])
    fd = (es[0] - es[1]) / (2 * ds)
    dtheta = (aux.theta_from(elec_scales={"L": s + ds}) - aux.theta_from(elec_scales={"L": s - ds})) / (2 * ds)
    lin = float(phi @ dtheta)
    assert abs(fd - lin) <= REL_SUM * abs(es[0]) / ds + 1e-7 * abs(lin), (fd, lin)


def test_coordinate_finite_difference(ala2):
    g, d, aux = ala2_setup(ala2)
    theta = aux.theta_from(elec_scales={"L": 0.8}, values={K(CK.TORSION, ("P", "L")): -0.5, K(CK.LJ_REP, ("P", "L")): 0.3})
    c = ctx(aux.system, ala2.positions, ala2.box)
    aux.set_state(c, AuxiliaryState(0, theta))
    e, f = ef(c)
    rng = np.random.default_rng(5)
    n = ala2.positions.shape[0]
    flat = np.concatenate([rng.choice(3 * 22, size=15, replace=False), 3 * 22 + rng.choice(3 * (n - 22), 15, replace=False)])
    margin = _cutoff_margin(ala2.positions, ala2.box, np.unique(flat // 3), 0.9)
    h = min(1e-5, margin / (4 * np.sqrt(3)))
    v = np.zeros(3 * n)
    v[flat] = rng.choice([-1.0, 1.0], size=flat.size)
    v = v.reshape(n, 3)
    c.setPositions((ala2.positions + h * v) * u.nanometer)
    ep = ef(c)[0]
    c.setPositions((ala2.positions - h * v) * u.nanometer)
    em = ef(c)[0]
    fd = -(ep - em) / (2 * h)
    an = float(np.sum(f * v))
    tol = 1e-14 * abs(e) * 10 / h + 1e-6 * abs(an)  # POLICY.md "finite-difference" (Σ|E_ch| ≈ 1.5 |E| here)
    assert abs(fd - an) <= tol, (fd, an, tol)


def test_rank1_matches_scaled_charges(ala2):
    g, d, aux = ala2_setup(ala2)
    s_l = 0.8
    theta = aux.theta_from(elec_scales={"L": s_l})
    c = ctx(aux.system, ala2.positions, ala2.box)
    aux.set_state(c, AuxiliaryState(0, theta))
    e_aux, f_aux = ef(c)
    # direct: copy of the original with L charges * s and exceptions scaled accordingly
    sys2 = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(ala2.system))
    nb = find_nonbonded(sys2)[1]
    in_l = g.atom_group == g.index("L")
    for i in np.flatnonzero(in_l):
        q, sig, eps = nb.getParticleParameters(int(i))
        nb.setParticleParameters(int(i), q * s_l, sig, eps)
    for i in range(nb.getNumExceptions()):
        p1, p2, qq, sig, eps = nb.getExceptionParameters(i)
        nb.setExceptionParameters(i, p1, p2, qq * (s_l ** (int(in_l[p1]) + int(in_l[p2]))), sig, eps)
    e_dir, f_dir = original_energy_forces(sys2, ala2.positions, ala2.box)
    assert abs(e_aux - e_dir) <= REL_SUM * 1e2 * abs(e_dir)
    assert np.abs(f_aux - f_dir).max() <= REL_SUM * 1e2 * np.abs(f_dir).max()
    # and the linear family U_0 + theta^T Phi_ref gives the same energy
    cv = ReferenceChannelEvaluator(ala2.system, d, channels=aux.active).evaluate(ala2.positions, ala2.box)
    phi_ref = np.array([cv.of(k)[0] for k in aux.active])
    e0, _ = original_energy_forces(ala2.system, ala2.positions, ala2.box)
    assert abs(e0 + theta @ phi_ref - e_dir) <= REL_SUM * 1e2 * abs(e_dir)


def test_domain_violation(ala2):
    g, d, aux = ala2_setup(ala2)
    c = ctx(aux.system, ala2.positions, ala2.box)
    theta = np.zeros(len(aux.active))
    theta[aux.index(K(CK.TORSION, ("P", "L")))] = 1.5
    with pytest.raises(DomainError, match="HDX-DOM-001"):
        aux.set_state(c, AuxiliaryState(0, theta))
    n = len(aux.active)
    with pytest.raises(DomainError, match="full decoupling"):
        build_auxiliary_system(ala2.system, d, ALA2_ACTIVE, FeasibleDomain(np.full(n, -1.0), np.full(n, 1.0)))
    # coupling constraint A theta <= b
    A = np.zeros((1, n))
    A[0, aux.index(K(CK.LJ_REP, ("P", "L")))] = 1.0
    dom = FeasibleDomain(np.full(n, -0.9), np.full(n, 1.0), A, np.array([0.1]))
    t = np.zeros(n)
    t[aux.index(K(CK.LJ_REP, ("P", "L")))] = 0.2
    assert not dom.contains(t)


def test_non_factorized_elec_rejected(ala2):
    g = GroupMap.from_selections(ala2.topology, residues={"P": [0, 2], "L": [1]}, rest="W")
    d = decompose_system(ala2.system, g)
    with pytest.raises(CapabilityError, match="HDX-CAP-002"):
        build_auxiliary_system(ala2.system, d, [K(CK.ELEC, ("P", "L"))])
    g2, d2, aux = ala2_setup(ala2)
    theta = aux.theta_from(elec_scales={"L": 0.8})
    theta[aux.index(K(CK.ELEC, ("P", "L")))] += 0.05  # cross block no longer s - 1
    c = ctx(aux.system, ala2.positions, ala2.box)
    with pytest.raises(CapabilityError, match="HDX-CAP-002"):
        aux.set_state(c, AuxiliaryState(0, theta))


def test_ptp1b_theta_zero(ptp1b):
    g = GroupMap.from_selections(
        ptp1b.topology, residues={"P": ptp1b_pocket_residues()}, selections={"W": water_ion_atoms(ptp1b.topology)}
    )
    d = decompose_system(ptp1b.system, g)
    active = [K(CK.TORSION, ("P",)), K(CK.LJ_ATTR, ("P",)), K(CK.EXC_LJ, ("P",)), K(CK.BOND, ("P",))]
    aux = build_auxiliary_system(ptp1b.system, d, active, FeasibleDomain(np.full(4, -0.5), np.full(4, 0.5)))
    c = ctx(aux.system, ptp1b.positions, ptp1b.box)
    aux.set_state(c, AuxiliaryState(0, np.zeros(4)))
    e, f = ef(c)
    e0, f0 = original_energy_forces(ptp1b.system, ptp1b.positions, ptp1b.box)
    assert abs(e - e0) <= REL_SUM * 1e2 * abs(e0)
    assert np.abs(f - f0).max() <= REL_SUM * 1e2 * np.abs(f0).max()
    phi = aux.phi(c)
    cv = ReferenceChannelEvaluator(ptp1b.system, d, channels=aux.active).evaluate(ptp1b.positions, ptp1b.box)
    ref = np.array([cv.of(k)[0] for k in aux.active])
    np.testing.assert_allclose(phi, ref, rtol=1e-11, atol=1e-9)
