"""Task 2 (M0-b): float64 reference evaluator, ELEC blocks by the polarization identity.

Thresholds (tolerance/POLICY.md, measured 2026-12-15):
  channel-sum restore: |sum E_ch - E_0| <= REL_SUM * sum|E_ch|,  max|sum F_ch - F_0| <= REL_SUM * max|F_0|
  finite difference:   see FD_* below
"""

from __future__ import annotations

import copy

import numpy as np
import openmm
import openmm.unit as u
import pytest

from conftest import ptp1b_pocket_residues, water_ion_atoms
from hdex.ir.channels import ChannelKey, ChannelKind
from hdex.ir.decompose import decompose_system
from hdex.ir.groups import GroupMap
from hdex.operators import reference as R
from hdex.operators.reference import ChannelValues, ReferenceChannelEvaluator, original_energy_forces
from hdex.pme import polarization as P

REL_SUM = 1e-12  # noise measured 1.3e-15 (ala2) .. 1.5e-14 (DHFR) relative; POLICY.md row "channel-sum"
FD_H = 1e-5  # nm, upper bound on the step
# |FD - analytic| <= FD_ROUND * sum|E_ch| / h + FD_REL * |analytic|   (POLICY.md row "finite-difference")
# measured: max error 7.0e-5 at h = 4.1e-7 (ELEC[W]); roundoff model 1e-15 * 3.7e4 / 4.1e-7 = 9e-5
FD_ROUND = 1e-14
FD_REL = 1e-6


def ala2_groups(ts):
    return GroupMap.from_selections(ts.topology, residues={"P": [0, 2], "L": [1]}, rest="W")


def frames(ts, n_extra, seed=0, sigma=0.003):
    rng = np.random.default_rng(seed)
    out = [ts.positions]
    for _ in range(n_extra):
        out.append(ts.positions + rng.normal(0.0, sigma, ts.positions.shape))
    return out


def assert_restores(cv: ChannelValues, e0: float, f0: np.ndarray):
    tol_e = REL_SUM * np.abs(cv.energy).sum()
    tol_f = REL_SUM * np.abs(f0).max()
    de = abs(cv.total_energy() - e0)
    df = np.abs(cv.total_forces() - f0).max()
    assert de <= tol_e, f"energy: |sum - E0| = {de:.3e} > {tol_e:.3e}"
    assert df <= tol_f, f"forces: max|sum - F0| = {df:.3e} > {tol_f:.3e}"


def copy_system(system):
    return openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))


# ------------------------------------------------------------------------------------------------ restore


def test_ala2_restores_frames(ala2):
    g = ala2_groups(ala2)
    d = decompose_system(ala2.system, g)
    ev = ReferenceChannelEvaluator(ala2.system, d)
    for x in frames(ala2, 2):
        cv = ev.evaluate(x, ala2.box)
        e0, f0 = original_energy_forces(ala2.system, x, ala2.box)
        assert_restores(cv, e0, f0)


def test_ala2_switching_restores(ala2):
    s = copy_system(ala2.system)
    nb = P.find_nonbonded(s)[1]
    nb.setUseSwitchingFunction(True)
    nb.setSwitchingDistance(0.75 * u.nanometer)
    g = ala2_groups(ala2)
    d = decompose_system(s, g)
    cv = ReferenceChannelEvaluator(s, d).evaluate(ala2.positions, ala2.box)
    e0, f0 = original_energy_forces(s, ala2.positions, ala2.box)
    assert_restores(cv, e0, f0)


@pytest.mark.parametrize("name", ["dhfr", pytest.param("ptp1b", marks=pytest.mark.slow)])
def test_big_restores(name, request):
    ts = request.getfixturevalue(name)
    if name == "dhfr":
        g = GroupMap.from_selections(
            ts.topology, residues={"P": [10, 11, 12, 40, 41, 90], "L": [26, 27]}, selections={"W": water_ion_atoms(ts.topology)}
        )
    else:
        g = GroupMap.from_selections(
            ts.topology, residues={"P": ptp1b_pocket_residues()}, selections={"W": water_ion_atoms(ts.topology)}
        )
    d = decompose_system(ts.system, g)
    cv = ReferenceChannelEvaluator(ts.system, d).evaluate(ts.positions, ts.box)
    e0, f0 = original_energy_forces(ts.system, ts.positions, ts.box)
    assert_restores(cv, e0, f0)


# ------------------------------------------------------------------------------------------------ polarization forms


def test_energy_and_polarization_forms_agree(ala2):
    g = ala2_groups(ala2)
    e1, f1 = P.elec_block_reference(ala2.system, g, "P", "L", ala2.positions, ala2.box, form="energy")
    e2, f2 = P.elec_block_reference(ala2.system, g, "P", "L", ala2.positions, ala2.box, form="polarization")
    scale = abs(e1) + 1.0
    assert abs(e1 - e2) <= REL_SUM * 1e3 * scale  # different cancellation pattern; still ~1e-12 of the block
    assert np.abs(f1 - f2).max() <= REL_SUM * 1e3 * (np.abs(f1).max() + 1.0)
    # quadratic-form version with explicit K: q_a^T K q_b = 1/4[(a+b)K(a+b) - (a-b)K(a-b)], (x)K(x) = 2 E(x)
    qs = P.group_charges(ala2.system, g)
    eng = P.ElecEngine(ala2.system)
    eng.set_positions(ala2.positions, ala2.box)
    qkq = lambda q: 2.0 * eng.energy_forces(q)[0]  # noqa: E731
    e3 = 0.25 * (qkq(qs["P"] + qs["L"]) - qkq(qs["P"] - qs["L"]))
    assert abs(e3 - e1) <= REL_SUM * 1e3 * scale


# ------------------------------------------------------------------------------------------------ finite difference


def _cutoff_margin(pos, box, atoms, rc):
    """min over pairs (i in atoms, any j) of | |r_ij| - rc | (orthorhombic minimum image)."""
    L = np.diag(box)
    m = np.inf
    for i in atoms:
        d = pos - pos[i]
        d -= L * np.round(d / L)
        r = np.linalg.norm(d, axis=1)
        r[i] = np.inf
        m = min(m, np.abs(r - rc).min())
    return m


def test_finite_difference_ala2(ala2):
    """Directional central differences along 4 random directions supported on 30 random atom components.

    Energies jump where a pair crosses the real-space / LJ cutoff (model property: no shift). The step is chosen
    so no pair involving a moved atom can cross the cutoff: |delta r_ij| <= 2*sqrt(3)*h < margin.
    """
    g = ala2_groups(ala2)
    d = decompose_system(ala2.system, g)
    ev = ReferenceChannelEvaluator(ala2.system, d)
    box = ala2.box
    assert np.allclose(box, np.diag(np.diag(box)))
    rng = np.random.default_rng(1)
    n = ala2.positions.shape[0]
    flat = rng.choice(3 * n, size=30, replace=False)
    rc = P.find_nonbonded(ala2.system)[1].getCutoffDistance().value_in_unit(u.nanometer)
    margin = _cutoff_margin(ala2.positions, box, np.unique(flat // 3), rc)
    h = min(FD_H, margin / (4 * np.sqrt(3)))
    base = ev.evaluate(ala2.positions, box)
    worst = 0.0
    for _ in range(4):
        v = np.zeros(3 * n)
        v[flat] = rng.choice([-1.0, 1.0], size=30)
        v = v.reshape(n, 3)
        ep = ev.evaluate(ala2.positions + h * v, box).energy
        em = ev.evaluate(ala2.positions - h * v, box).energy
        fd = -(ep - em) / (2 * h)
        an = np.einsum("cij,ij->c", base.forces, v)
        tol = FD_ROUND * np.abs(base.energy).sum() / h + FD_REL * np.abs(an)
        err = np.abs(fd - an) / tol
        worst = max(worst, err.max())
        bad = [(str(k), fd[i], an[i]) for i, k in enumerate(base.registry.keys) if err[i] > 1.0]
        assert not bad, f"FD mismatch (h={h:.2e}): {bad}"
    print(f"FD: margin {margin:.3e} nm, h {h:.3e} nm, worst error / tolerance {worst:.3e}")


# ------------------------------------------------------------------------------------------------ non-neutral groups


def _charged_variant(ala2, dq_p, dq_l):
    """ala2 copy with +dq_p on one P atom and +dq_l on one L atom."""
    s = copy_system(ala2.system)
    nb = P.find_nonbonded(s)[1]
    g = ala2_groups(ala2)
    for atom, dq in ((int(g.atoms("P")[1]), dq_p), (int(g.atoms("L")[1]), dq_l)):
        q, sig, eps = nb.getParticleParameters(atom)
        nb.setParticleParameters(atom, q + dq * u.elementary_charge, sig, eps)
    return s, g


@pytest.mark.parametrize("dq", [(1.0, -1.0), (1.0, 0.0)], ids=["P+1_L-1", "net+1"])
def test_non_neutral_groups_restore(ala2, dq):
    s, g = _charged_variant(ala2, *dq)
    qs = P.group_charges(s, g)
    assert abs(qs["P"].sum() - round(qs["P"].sum())) < 1e-6 and abs(qs["P"].sum()) > 0.5
    d = decompose_system(s, g)
    cv = ReferenceChannelEvaluator(s, d).evaluate(ala2.positions, ala2.box)
    e0, f0 = original_energy_forces(s, ala2.positions, ala2.box)
    assert_restores(cv, e0, f0)


# ------------------------------------------------------------------------------------------------ defect injection


def test_defect_missing_14_exception(ala2):
    g = ala2_groups(ala2)
    d = decompose_system(ala2.system, g)
    t = next(t for t, k in d.assignments if t[2] == "elec" and isinstance(t[1], int))
    bad = copy.copy(d)
    object.__setattr__(bad, "assignments", tuple(a for a in d.assignments if a[0] != t))
    cv = ReferenceChannelEvaluator(ala2.system, bad).evaluate(ala2.positions, ala2.box)
    e0, f0 = original_energy_forces(ala2.system, ala2.positions, ala2.box)
    with pytest.raises(AssertionError):
        assert_restores(cv, e0, f0)


def test_defect_block_with_other_pme_grid(ala2):
    g = ala2_groups(ala2)
    d = decompose_system(ala2.system, g)
    ev = ReferenceChannelEvaluator(ala2.system, d)
    cv = ev.evaluate(ala2.positions, ala2.box)
    alpha, nx, ny, nz = ev.pme_params
    e_bad, f_bad = P.elec_block_reference(
        ala2.system, g, "P", "L", ala2.positions, ala2.box, pme_params=(alpha, nx + 4, ny + 4, nz + 4)
    )
    i = cv.registry.index(ChannelKey(ChannelKind.ELEC, ("P", "L")))
    energy, forces = cv.energy.copy(), cv.forces.copy()
    energy[i], forces[i] = e_bad, f_bad
    e0, f0 = original_energy_forces(ala2.system, ala2.positions, ala2.box)
    with pytest.raises(AssertionError):
        assert_restores(ChannelValues(cv.registry, energy, forces), e0, f0)


def test_defect_quarter_on_energies(ala2, monkeypatch):
    g = ala2_groups(ala2)
    d = decompose_system(ala2.system, g)
    # "1/4 on energies": 1/4[E(a+b) - E(a-b)] = half the cross block
    monkeypatch.setattr(R, "cross_from_energies", lambda e_ab, e_a, e_b: 0.5 * (e_ab - e_a - e_b))
    cv = ReferenceChannelEvaluator(ala2.system, d).evaluate(ala2.positions, ala2.box)
    e0, f0 = original_energy_forces(ala2.system, ala2.positions, ala2.box)
    with pytest.raises(AssertionError):
        assert_restores(cv, e0, f0)
