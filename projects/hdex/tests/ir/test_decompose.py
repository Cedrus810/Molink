"""Task 1 (M0-a): groups, channels, decomposition audit."""

from __future__ import annotations

import copy

import numpy as np
import openmm
import pytest

from conftest import ptp1b_pocket_residues, water_ion_atoms
from hdex.errors import CapabilityError, GroupError, HdexError
from hdex.ir.channels import ChannelKey, ChannelKind
from hdex.ir.decompose import decompose_system
from hdex.ir.groups import GroupMap


def ala2_groups(ts):
    # residues: 0 ACE, 1 ALA, 2 NME, then waters
    return GroupMap.from_selections(ts.topology, residues={"P": [0, 2], "L": [1]}, rest="W")


def _copy_system(system):
    return openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))


def test_ala2_noncontiguous_groups(ala2):
    g = ala2_groups(ala2)
    assert g.names == ("P", "L", "W")
    assert np.all(np.bincount(g.atom_group, minlength=3) > 0)
    assert g.atom_group.size == ala2.system.getNumParticles()
    p = g.atoms("P")
    # two non-contiguous segments (ACE and NME)
    assert np.count_nonzero(np.diff(p) > 1) == 1
    res = {a.index: a.residue.index for a in ala2.topology.atoms()}
    assert {res[i] for i in p} == {0, 2}


def test_overlap_rejected(ala2):
    with pytest.raises(GroupError) as e:
        GroupMap.from_selections(ala2.topology, selections={"A": [0, 1, 2], "B": [2, 3]})
    assert e.value.code == "HDX-GRP-001"
    assert "atom 2" in str(e.value)


def test_ala2_audit_ok(ala2):
    d = decompose_system(ala2.system, ala2_groups(ala2))
    rep = d.audit()
    assert rep.ok, rep.summary()
    assert d.ignored_forces == ("CMMotionRemover",)
    kinds = {k.kind for k in d.registry}
    assert kinds == set(ChannelKind)  # all channel kinds occur in ala2


@pytest.mark.parametrize("name", ["dhfr", "ptp1b"])
def test_big_systems_audit_ok(name, request):
    ts = request.getfixturevalue(name)
    if name == "ptp1b":
        g = GroupMap.from_selections(
            ts.topology,
            residues={"P": ptp1b_pocket_residues()},
            selections={"W": water_ion_atoms(ts.topology)},
            rest="R",
        )
        res = sorted({a.residue.index for a in ts.topology.atoms() if g.atom_group[a.index] == g.index("P")})
        assert np.count_nonzero(np.diff(res) > 1) >= 2  # non-contiguous pocket
    else:
        g = GroupMap.from_selections(
            ts.topology, residues={"P": [10, 11, 12, 40, 41, 90]}, selections={"W": water_ion_atoms(ts.topology)}
        )
    d = decompose_system(ts.system, g)
    rep = d.audit()
    assert rep.ok, rep.summary()


def test_barostat_rejected(ala2):
    s = _copy_system(ala2.system)
    s.addForce(openmm.MonteCarloBarostat(1.0, 300.0))
    with pytest.raises(CapabilityError) as e:
        decompose_system(s, ala2_groups(ala2))
    assert e.value.code == "HDX-CAP-001" and "MonteCarloBarostat" in str(e.value)


def test_unsupported_forces_rejected(ala2):
    g = ala2_groups(ala2)
    s = _copy_system(ala2.system)
    s.addForce(openmm.CMAPTorsionForce())
    with pytest.raises(CapabilityError, match="CMAPTorsionForce"):
        decompose_system(s, g)
    s = _copy_system(ala2.system)
    s.addForce(openmm.CustomExternalForce("x"))
    with pytest.raises(CapabilityError, match="CustomExternalForce"):
        decompose_system(s, g)
    s = _copy_system(ala2.system)
    s.setVirtualSite(5, openmm.TwoParticleAverageSite(4, 6, 0.5, 0.5))
    with pytest.raises(CapabilityError, match="particle 5 is a virtual site"):
        decompose_system(s, g)


def test_defect_injection_duplicate_exception(ala2):
    d = decompose_system(ala2.system, ala2_groups(ala2))
    # pick an exception with chargeProd != 0 and also assign its electrostatics to the ELEC block
    t, k = next((t, k) for t, k in d.assignments if t[2] == "elec" and isinstance(t[1], int))
    bad = (t, ChannelKey(ChannelKind.ELEC, k.groups[:1]))
    d2 = copy.copy(d)
    object.__setattr__(d2, "assignments", d.assignments + (bad,))
    rep = d2.audit()
    assert not rep.ok
    assert any(item[0] == t for item in rep.duplicated)
    assert any(item[0] == t for item in rep.wrong_channel)
    with pytest.raises(HdexError, match="HDX-AUD-001"):
        rep.raise_if_failed()
    # and a dropped term is reported missing
    d3 = copy.copy(d)
    object.__setattr__(d3, "assignments", tuple(a for a in d.assignments if a[0] != t))
    rep3 = d3.audit()
    assert not rep3.ok and t in rep3.missing


def test_constraints_and_water_exceptions(ala2):
    g = ala2_groups(ala2)
    d = decompose_system(ala2.system, g)
    s = ala2.system
    assert s.getNumConstraints() > 0
    # no term id refers to a constraint: only bonded / nonbonded forces own terms
    force_cls = {type(s.getForce(t[0])).__name__ for t, _ in d.assignments}
    assert force_cls <= {"HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce", "NonbondedForce"}
    # every water-internal exception belongs to the W internal ELEC block
    nb = s.getForce(d.nonbonded_index)
    w = set(g.atoms("W").tolist())
    owner = d.term_owner
    n_w = 0
    for i in range(nb.getNumExceptions()):
        p1, p2, *_ = nb.getExceptionParameters(i)
        if p1 in w and p2 in w:
            n_w += 1
            assert owner[(d.nonbonded_index, i, "excl")] == ChannelKey(ChannelKind.ELEC, ("W",))
            assert (d.nonbonded_index, i, "elec") not in owner  # TIP3P intramolecular: pure exclusion
    n_waters = sum(1 for r in ala2.topology.residues() if r.name in ("HOH", "WAT"))
    assert n_w == 3 * n_waters
