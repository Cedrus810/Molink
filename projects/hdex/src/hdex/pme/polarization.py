"""Electrostatic blocks via the polarization identity on OpenMM's own PME (plan Task 2).

OpenMM returns the energy E(q) = 1/2 q^T K q (K = reciprocal + real space + excluded-pair correction + self +
neutralizing background, for the fixed PME parameters). In energy form

    ELEC_aa = E(q_a)
    q_a^T K q_b = E(q_a + q_b) - E(q_a) - E(q_b) = 1/2 [E(q_a + q_b) - E(q_a - q_b)]

(the quadratic-form version is 1/4 [(q_a+q_b)^T K (q_a+q_b) - (q_a-q_b)^T K (q_a-q_b)]; multiplying *energies*
by 1/4 is off by a factor of 2 — plan Task 2, numerically checked 2026-12-13).

Every evaluation uses a NonbondedForce copy with LJ off, dispersion correction off, all exception chargeProd and
epsilon set to 0 (exception pairs stay excluded pairs; 1-4 electrostatics is EXC_ELEC), and the PME parameters
(alpha, nx, ny, nz) set explicitly to the values the original System uses in a Context.
"""

from __future__ import annotations

import numpy as np
import openmm
import openmm.unit as u

from ..errors import CapabilityError
from ..ir.groups import GroupMap

_E = u.kilojoule_per_mole
_F = u.kilojoule_per_mole / u.nanometer


def find_nonbonded(system: openmm.System) -> tuple[int, openmm.NonbondedForce]:
    hits = [(i, f) for i, f in enumerate(system.getForces()) if isinstance(f, openmm.NonbondedForce)]
    if len(hits) != 1:
        raise CapabilityError("HDX-CAP-001", f"expected exactly one NonbondedForce, found {len(hits)}")
    return hits[0]


def pme_parameters_in_context(system: openmm.System, platform: str = "Reference") -> tuple[float, int, int, int]:
    """(alpha [1/nm], nx, ny, nz) the original System actually uses on ``platform``."""
    _, nb = find_nonbonded(system)
    s = openmm.System()
    for i in range(system.getNumParticles()):
        s.addParticle(system.getParticleMass(i))
    s.setDefaultPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
    s.addForce(openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(nb)))
    ctx = openmm.Context(s, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName(platform))
    alpha, nx, ny, nz = s.getForce(0).getPMEParametersInContext(ctx)
    del ctx
    return float(alpha), int(nx), int(ny), int(nz)


def _bare_system(system: openmm.System) -> openmm.System:
    s = openmm.System()
    for i in range(system.getNumParticles()):
        s.addParticle(system.getParticleMass(i))
    s.setDefaultPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
    return s


class ElecEngine:
    """E(q) and its forces for arbitrary charge vectors, with the original exclusions and fixed PME parameters."""

    def __init__(self, system: openmm.System, platform: str = "Reference", pme_params=None, properties=None):
        _, nb = find_nonbonded(system)
        self.n = system.getNumParticles()
        if pme_params is None:
            pme_params = pme_parameters_in_context(system, platform)
        self.pme_params = tuple(pme_params)
        f = openmm.NonbondedForce()
        f.setNonbondedMethod(openmm.NonbondedForce.PME)
        f.setCutoffDistance(nb.getCutoffDistance())
        f.setEwaldErrorTolerance(nb.getEwaldErrorTolerance())
        f.setUseDispersionCorrection(False)
        f.setUseSwitchingFunction(False)
        f.setExceptionsUsePeriodicBoundaryConditions(nb.getExceptionsUsePeriodicBoundaryConditions())
        f.setIncludeDirectSpace(nb.getIncludeDirectSpace())
        alpha, nx, ny, nz = self.pme_params
        f.setPMEParameters(alpha, nx, ny, nz)
        # start from the original charges: with all charges zero the GPU platforms skip PME entirely
        # (CUDA then reports PME parameters (0, 0, ...) and cannot switch charges on later; 2026-12-15 smoke)
        q0 = np.array([nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge) for i in range(self.n)])
        for i in range(self.n):
            f.addParticle(float(q0[i]), 1.0, 0.0)
        for i in range(nb.getNumExceptions()):
            p1, p2, *_ = nb.getExceptionParameters(i)
            f.addException(p1, p2, 0.0, 1.0, 0.0)
        self.force = f
        s = _bare_system(system)
        s.addForce(f)
        plat = openmm.Platform.getPlatformByName(platform)
        self.context = openmm.Context(s, openmm.VerletIntegrator(0.001), plat, dict(properties or {}))
        got = tuple(f.getPMEParametersInContext(self.context))
        if not (np.isclose(got[0], alpha, rtol=1e-12, atol=0) and tuple(map(int, got[1:])) == (nx, ny, nz)):
            raise RuntimeError(f"PME parameters not honoured: asked {self.pme_params}, context uses {got}")
        self._charges = q0
        self._pos_seq = None

    def set_positions(self, positions_nm: np.ndarray, box_nm: np.ndarray) -> None:
        self.context.setPeriodicBoxVectors(*[openmm.Vec3(*row) for row in np.asarray(box_nm, float)])
        self.context.setPositions(np.asarray(positions_nm, float) * u.nanometer)

    def energy_forces(self, charges: np.ndarray) -> tuple[float, np.ndarray]:
        charges = np.asarray(charges, float)
        changed = np.flatnonzero(charges != self._charges)
        if changed.size:
            for i in changed:
                self.force.setParticleParameters(int(i), float(charges[i]), 1.0, 0.0)
            self.force.updateParametersInContext(self.context)
            self._charges = charges.copy()
        st = self.context.getState(getEnergy=True, getForces=True)
        return st.getPotentialEnergy().value_in_unit(_E), np.asarray(st.getForces(asNumpy=True).value_in_unit(_F))


class MultiElecEngine:
    """E(q_k) for a fixed set of charge vectors q_k, all in one Context: one NonbondedForce copy per vector (same
    exclusions, LJ off, exceptions zeroed, PME parameters fixed), each in its own force group. An evaluation sets the
    coordinates once and reads one group energy per vector; no parameter upload (ElecEngine re-uploads the charges
    for every vector: 0.13-0.20 s per Phi on DHFR / 2080 Ti, experiments/2026-12-16_rank1_probe/cost_before.log)."""

    MAX = 32

    def __init__(self, system: openmm.System, charge_vectors: dict, platform: str = "Reference", pme_params=None,
                 properties=None):
        if len(charge_vectors) > self.MAX:
            raise ValueError(f"{len(charge_vectors)} charge vectors > {self.MAX} force groups")
        _, nb = find_nonbonded(system)
        self.n = system.getNumParticles()
        if pme_params is None:
            pme_params = pme_parameters_in_context(system, platform)
        self.pme_params = tuple(pme_params)
        alpha, nx, ny, nz = self.pme_params
        s = _bare_system(system)
        self.group_of = {}
        forces = []
        for g, (name, q) in enumerate(charge_vectors.items()):
            q = np.asarray(q, float)
            f = openmm.NonbondedForce()
            f.setNonbondedMethod(openmm.NonbondedForce.PME)
            f.setCutoffDistance(nb.getCutoffDistance())
            f.setEwaldErrorTolerance(nb.getEwaldErrorTolerance())
            f.setUseDispersionCorrection(False)
            f.setUseSwitchingFunction(False)
            f.setExceptionsUsePeriodicBoundaryConditions(nb.getExceptionsUsePeriodicBoundaryConditions())
            f.setIncludeDirectSpace(nb.getIncludeDirectSpace())
            f.setPMEParameters(alpha, nx, ny, nz)
            for i in range(self.n):
                f.addParticle(float(q[i]), 1.0, 0.0)
            for i in range(nb.getNumExceptions()):
                p1, p2, *_ = nb.getExceptionParameters(i)
                f.addException(p1, p2, 0.0, 1.0, 0.0)
            f.setForceGroup(g)
            s.addForce(f)
            forces.append((f, bool(np.any(q != 0.0))))
            self.group_of[name] = g
        plat = openmm.Platform.getPlatformByName(platform)
        self.context = openmm.Context(s, openmm.VerletIntegrator(0.001), plat, dict(properties or {}))
        for f, nonzero in forces:  # an all-zero vector has no PME on GPU platforms (energy 0 is still right)
            if not nonzero:
                continue
            got = tuple(f.getPMEParametersInContext(self.context))
            if not (np.isclose(got[0], alpha, rtol=1e-12, atol=0) and tuple(map(int, got[1:])) == (nx, ny, nz)):
                raise RuntimeError(f"PME parameters not honoured: asked {self.pme_params}, context uses {got}")

    def energies(self, positions_nm: np.ndarray, box_nm: np.ndarray) -> dict:
        self.context.setPeriodicBoxVectors(*[openmm.Vec3(*row) for row in np.asarray(box_nm, float)])
        self.context.setPositions(np.asarray(positions_nm, float) * u.nanometer)
        return {name: self.context.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(_E)
                for name, g in self.group_of.items()}


def group_charges(system: openmm.System, groups: GroupMap) -> dict[str, np.ndarray]:
    _, nb = find_nonbonded(system)
    q = np.array([nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge) for i in range(nb.getNumParticles())])
    return {name: np.where(groups.atom_group == gi, q, 0.0) for gi, name in enumerate(groups.names)}


def cross_from_energies(e_sum: float, e_a: float, e_b: float) -> float:
    """q_a^T K q_b from energies E(q_a + q_b), E(q_a), E(q_b) (energy form, coefficient 1)."""
    return e_sum - e_a - e_b


def elec_block_reference(
    system: openmm.System, groups: GroupMap, a: str, b: str, positions_nm, box_nm, form: str = "energy",
    pme_params=None, platform: str = "Reference",
) -> tuple[float, np.ndarray]:
    """a == b: 1/2 q_a^T K q_a; a != b: q_a^T K q_b. Energy (kJ/mol) and forces on all atoms (kJ/mol/nm).

    form="energy":       E(q_a+q_b) - E(q_a) - E(q_b)
    form="polarization": 1/2 [E(q_a+q_b) - E(q_a-q_b)]
    """
    qs = group_charges(system, groups)
    eng = ElecEngine(system, platform, pme_params)
    eng.set_positions(positions_nm, box_nm)
    if a == b:
        return eng.energy_forces(qs[a])
    if form == "energy":
        e_ab, f_ab = eng.energy_forces(qs[a] + qs[b])
        e_a, f_a = eng.energy_forces(qs[a])
        e_b, f_b = eng.energy_forces(qs[b])
        return cross_from_energies(e_ab, e_a, e_b), f_ab - f_a - f_b
    if form == "polarization":
        e_p, f_p = eng.energy_forces(qs[a] + qs[b])
        e_m, f_m = eng.energy_forces(qs[a] - qs[b])
        return 0.5 * (e_p - e_m), 0.5 * (f_p - f_m)
    raise ValueError(form)
