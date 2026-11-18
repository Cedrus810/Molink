"""Small synthetic OpenMM Systems for the ADR-005 importer tests.

A random-walk chain with one HarmonicBond/Angle/PeriodicTorsion entry per
consecutive pair/triple/quadruple and a NoCutoff NonbondedForce with
1-2/1-3 exclusions and scaled 1-4 exceptions (Amber-style 1/1.2 and 1/2).
Torsion phases are drawn uniformly in [0, 2pi): with phases restricted to
0 or pi the energy is blind to the sign of the dihedral angle, so these
systems are what pins the dihedral sign convention against OpenMM.
"""

from __future__ import annotations

import numpy as np
import openmm
import openmm.app as app


def synthetic_system(n_atoms: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    pos = _chain(n_atoms, rng)
    system = openmm.System()
    for _ in range(n_atoms):
        system.addParticle(12.0)

    q = rng.uniform(-0.5, 0.5, n_atoms)
    sig = rng.uniform(0.25, 0.35, n_atoms)
    eps = rng.uniform(0.1, 0.8, n_atoms)
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    for i in range(n_atoms):
        nb.addParticle(q[i], sig[i], eps[i])

    bonds = openmm.HarmonicBondForce()
    angles = openmm.HarmonicAngleForce()
    torsions = openmm.PeriodicTorsionForce()
    for i in range(n_atoms - 1):
        bonds.addBond(i, i + 1, rng.uniform(0.14, 0.16),
                      rng.uniform(1e5, 3e5))
        nb.addException(i, i + 1, 0.0, 0.1, 0.0)
    for i in range(n_atoms - 2):
        angles.addAngle(i, i + 1, i + 2, rng.uniform(1.8, 2.0),
                        rng.uniform(300.0, 600.0))
        nb.addException(i, i + 2, 0.0, 0.1, 0.0)
    for i in range(n_atoms - 3):
        for per in (1, 2, 3):
            torsions.addTorsion(i, i + 1, i + 2, i + 3, per,
                                rng.uniform(0.0, 2 * np.pi),
                                rng.uniform(0.5, 5.0))
        nb.addException(i, i + 3, q[i] * q[i + 3] / 1.2,
                        0.5 * (sig[i] + sig[i + 3]),
                        0.5 * np.sqrt(eps[i] * eps[i + 3]))
    for f in (bonds, angles, torsions, nb):
        system.addForce(f)

    top = app.Topology()
    res = top.addResidue("UNK", top.addChain())
    for i in range(n_atoms):
        top.addAtom(f"C{i}", app.element.carbon, res)
    return system, top, pos


def _chain(n: int, rng) -> np.ndarray:
    """Random walk with 0.15 nm steps; resampled until every non-bonded
    pair is at least 0.2 nm apart (keeps LJ and torsions well-conditioned)."""
    while True:
        pos = [np.zeros(3)]
        for _ in range(n - 1):
            step = rng.normal(size=3)
            pos.append(pos[-1] + 0.15 * step / np.linalg.norm(step))
        pos = np.asarray(pos)
        d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
        far = np.abs(np.subtract.outer(np.arange(n), np.arange(n))) > 1
        if np.all(d[far] > 0.2):
            return pos


def openmm_reference_terms(system, positions):
    """Per-force (energy, forces) from a Reference context, keyed by the
    OpenMM Force class name (one force of each kind assumed)."""
    import openmm.unit as unit
    system = openmm.XmlSerializer.deserialize(
        openmm.XmlSerializer.serialize(system))
    for k, f in enumerate(system.getForces()):
        f.setForceGroup(k)
    ctx = openmm.Context(system, openmm.VerletIntegrator(0.001),
                         openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    out = {}
    for k, f in enumerate(system.getForces()):
        st = ctx.getState(getEnergy=True, getForces=True, groups={k})
        out[type(f).__name__] = (
            st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            st.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer))
    del ctx
    return out


# imported term name for each OpenMM force kind (importer naming)
TERM_FOR_FORCE = {"HarmonicBondForce": "bonds_1",
                  "HarmonicAngleForce": "angles_1",
                  "PeriodicTorsionForce": "torsions_1",
                  "NonbondedForce": "nonbonded_1"}
