"""float64 reference evaluator: energy and forces of every channel (plan Task 2).

How each channel kind is evaluated (all on an OpenMM platform, default Reference, plus one analytic term):

* BOND / ANGLE / TORSION: a copy of the original force holding only the channel's terms.
* EXC_ELEC / EXC_LJ: CustomBondForce over the channel's exceptions, ``C*qq/r`` and ``4*eps*((sig/r)^12-(sig/r)^6)``;
  C is measured from OpenMM itself (one exception, NoCutoff) so the Coulomb constant is OpenMM's.
* LJ_REP / LJ_ATTR: CustomNonbondedForce with one interaction group, same cutoff and switching as the original,
  every exception pair excluded, no long-range correction. WCA split: rep = (LJ + eps)·step(rmin - r),
  attr = LJ - rep, rmin = 2^(1/6)·sigma, so rep + attr = LJ pair by pair (switching multiplies both).
* ELEC: polarization identity on OpenMM's PME (``hdex.pme.polarization``).
* LJ_DISP: OpenMM's dispersion correction split over group pairs (analytic proportions, total read from OpenMM;
  NVT constant, zero force), see ``dispersion_by_group_pair``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import openmm
import openmm.unit as u
from scipy import integrate

from ..ir.channels import ChannelKey, ChannelKind, ChannelRegistry
from ..ir.decompose import Decomposition
from ..pme.polarization import ElecEngine, cross_from_energies, find_nonbonded

_E = u.kilojoule_per_mole
_F = u.kilojoule_per_mole / u.nanometer
MAX_GROUPS = 32


@dataclass(frozen=True)
class ChannelValues:
    registry: ChannelRegistry
    energy: np.ndarray  # float64[n_ch], kJ/mol
    forces: np.ndarray  # float64[n_ch, n_atoms, 3], kJ/mol/nm

    def total_energy(self) -> float:
        return float(self.energy.sum())

    def total_forces(self) -> np.ndarray:
        return self.forces.sum(axis=0)

    def of(self, key: ChannelKey) -> tuple[float, np.ndarray]:
        i = self.registry.index(key)
        return float(self.energy[i]), self.forces[i]


_COULOMB = {}


def coulomb_constant() -> float:
    """OpenMM's ONE_4PI_EPS0 (kJ nm / mol / e^2), measured with one exception at 1 nm."""
    if "c" not in _COULOMB:
        s = openmm.System()
        s.addParticle(1.0)
        s.addParticle(1.0)
        f = openmm.NonbondedForce()
        f.addParticle(0.0, 1.0, 0.0)
        f.addParticle(0.0, 1.0, 0.0)
        f.addException(0, 1, 1.0, 1.0, 0.0)
        s.addForce(f)
        ctx = openmm.Context(s, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
        ctx.setPositions([openmm.Vec3(0, 0, 0), openmm.Vec3(1, 0, 0)] * u.nanometer)
        _COULOMB["c"] = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(_E)
        del ctx
    return _COULOMB["c"]


LJ_EXPR = "4*eps*((sigma/r)^12-(sigma/r)^6)"
WCA_REP = f"(LJ+eps)*step(rmin-r); LJ={LJ_EXPR}; rmin=2^(1/6)*sigma"
WCA_ATTR = f"LJ-(LJ+eps)*step(rmin-r); LJ={LJ_EXPR}; rmin=2^(1/6)*sigma"
MIX = "; sigma=0.5*(sigma1+sigma2); eps=sqrt(eps1*eps2)"


def make_lj_block_force(nb: openmm.NonbondedForce, part: str, atom_group, a: int, b: int) -> openmm.CustomNonbondedForce:
    """LJ part (``rep`` / ``attr``) of block (a, b), a <= b. Every particle stays in the force (so the platform's
    neighbor list is used); a per-particle group index masks the block. Interaction groups are not used: on the
    Reference platform they loop over all |A|·|B| pairs (DHFR W–W block took minutes, 2026-12-15)."""
    if a == b:
        mask = f"delta(g1-{a})*delta(g2-{a})"
    else:
        mask = f"(delta(g1-{a})*delta(g2-{b})+delta(g1-{b})*delta(g2-{a}))"
    body, defs = {"rep": WCA_REP, "attr": WCA_ATTR}[part].split(";", 1)
    expr = f"{mask}*({body});{defs}{MIX}"
    f = openmm.CustomNonbondedForce(expr)
    f.addPerParticleParameter("sigma")
    f.addPerParticleParameter("eps")
    f.addPerParticleParameter("g")
    f.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffPeriodic)
    f.setCutoffDistance(nb.getCutoffDistance())
    f.setUseSwitchingFunction(nb.getUseSwitchingFunction())
    if nb.getUseSwitchingFunction():
        f.setSwitchingDistance(nb.getSwitchingDistance())
    f.setUseLongRangeCorrection(False)
    for i in range(nb.getNumParticles()):
        _, sig, eps = nb.getParticleParameters(i)
        f.addParticle([sig.value_in_unit(u.nanometer), eps.value_in_unit(_E), float(atom_group[i])])
    for i in range(nb.getNumExceptions()):
        p1, p2, *_ = nb.getExceptionParameters(i)
        f.addExclusion(p1, p2)
    return f


def make_exception_force(nb: openmm.NonbondedForce, kind: ChannelKind, exc_indices) -> openmm.CustomBondForce:
    if kind is ChannelKind.EXC_ELEC:
        f = openmm.CustomBondForce(f"{coulomb_constant()!r}*qq/r")
        f.addPerBondParameter("qq")
    else:
        f = openmm.CustomBondForce("4*eps*((sig/r)^12-(sig/r)^6)")
        f.addPerBondParameter("sig")
        f.addPerBondParameter("eps")
    f.setUsesPeriodicBoundaryConditions(nb.getExceptionsUsePeriodicBoundaryConditions())
    for i in exc_indices:
        p1, p2, qq, sig, eps = nb.getExceptionParameters(i)
        if kind is ChannelKind.EXC_ELEC:
            f.addBond(p1, p2, [qq.value_in_unit(u.elementary_charge**2)])
        else:
            f.addBond(p1, p2, [sig.value_in_unit(u.nanometer), eps.value_in_unit(_E)])
    return f


def make_bonded_force(src, term_indices):
    name = type(src).__name__
    if name == "HarmonicBondForce":
        f = openmm.HarmonicBondForce()
        for i in term_indices:
            f.addBond(*src.getBondParameters(i))
    elif name == "HarmonicAngleForce":
        f = openmm.HarmonicAngleForce()
        for i in term_indices:
            f.addAngle(*src.getAngleParameters(i))
    elif name == "PeriodicTorsionForce":
        f = openmm.PeriodicTorsionForce()
        for i in term_indices:
            f.addTorsion(*src.getTorsionParameters(i))
    else:
        raise TypeError(name)
    f.setUsesPeriodicBoundaryConditions(src.usesPeriodicBoundaryConditions())
    return f


def channel_forces(decomposition: Decomposition, keys=None) -> dict:
    """ChannelKey -> list of OpenMM Forces (summed) for every channel evaluated by plain forces (all but ELEC and
    LJ_DISP)."""
    d = decomposition
    system = d.system
    nbi, nb = find_nonbonded(system)
    by_key: dict = {}
    for t, k in d.assignments:
        if keys is None or k in keys:
            by_key.setdefault(k, []).append(t)
    out = {}
    for k, terms in by_key.items():
        if k.kind in (ChannelKind.BOND, ChannelKind.ANGLE, ChannelKind.TORSION):
            # one copy per source force: a channel may draw terms from several forces of the same class
            # (term indices are local to their force; review 2026-12-15)
            per_force: dict = {}
            for t in terms:
                per_force.setdefault(t[0], []).append(t[1])
            out[k] = [make_bonded_force(system.getForce(fi), idx) for fi, idx in sorted(per_force.items())]
        elif k.kind in (ChannelKind.EXC_ELEC, ChannelKind.EXC_LJ):
            out[k] = [make_exception_force(nb, k.kind, [t[1] for t in terms])]
        elif k.kind in (ChannelKind.LJ_REP, ChannelKind.LJ_ATTR):
            (t,) = terms
            a, b = t[1]
            part = "rep" if k.kind is ChannelKind.LJ_REP else "attr"
            out[k] = [make_lj_block_force(nb, part, d.groups.atom_group, a, b)]
    return out


# ---------------------------------------------------------------------------------------------- dispersion


def _switch_integrals(rc: float, rs: float) -> tuple[float, float]:
    """J12 = ∫_rs^rc (1-S) r^-10 dr, J6 = ∫_rs^rc (1-S) r^-4 dr, OpenMM switching S(x)=1-10x^3+15x^4-6x^5."""

    def one_minus_s(r):
        x = (r - rs) / (rc - rs)
        return 10 * x**3 - 15 * x**4 + 6 * x**5

    kw = dict(epsabs=0.0, epsrel=1e-13, limit=200)
    j12 = integrate.quad(lambda r: one_minus_s(r) * r**-10, rs, rc, **kw)[0]
    j6 = integrate.quad(lambda r: one_minus_s(r) * r**-4, rs, rc, **kw)[0]
    return j12, j6


def openmm_dispersion_coefficient(system: openmm.System) -> float:
    """OpenMM's own dispersion-correction coefficient C (E_disp = C / V), read from a Context.

    A copy of the NonbondedForce (charges and exceptions zeroed, CutoffPeriodic: the coefficient does not depend on
    the periodic method) is evaluated with the particles on a cubic lattice whose spacing exceeds the cutoff, so no
    pair interacts and the energy is exactly C / V. Needed because OpenMM's closed-form switching integral loses
    precision as the switching distance approaches the cutoff (relative 4e-10 at rs/rc = 0.83, 1.6e-4 at 0.99 on
    ala2, 2026-12-15, experiments/2026-12-15_task2_probe/switch2.py).
    """
    _, nb = find_nonbonded(system)
    n = nb.getNumParticles()
    rc = nb.getCutoffDistance().value_in_unit(u.nanometer)
    f = openmm.NonbondedForce()
    f.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic)
    f.setCutoffDistance(rc)
    f.setUseDispersionCorrection(True)
    f.setUseSwitchingFunction(nb.getUseSwitchingFunction())
    if nb.getUseSwitchingFunction():
        f.setSwitchingDistance(nb.getSwitchingDistance())
    for i in range(n):
        _, sig, eps = nb.getParticleParameters(i)
        f.addParticle(0.0, sig, eps)
    s = openmm.System()
    for i in range(n):
        s.addParticle(1.0)
    m = int(math.ceil(n ** (1.0 / 3.0)))
    spacing = 1.5 * rc
    edge = m * spacing
    s.setDefaultPeriodicBoxVectors(openmm.Vec3(edge, 0, 0), openmm.Vec3(0, edge, 0), openmm.Vec3(0, 0, edge))
    s.addForce(f)
    idx = np.arange(n)
    pos = np.stack([idx % m, (idx // m) % m, idx // (m * m)], axis=1) * spacing
    ctx = openmm.Context(s, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(pos * u.nanometer)
    e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(_E)
    del ctx
    return e * edge**3


def dispersion_by_group_pair(system: openmm.System, groups, box_nm, coefficient: float | None = None
                             ) -> dict[tuple[int, int], float]:
    """OpenMM's dispersion correction E = C/V split over group pairs (a <= b), summing to the total.

    E = 8 pi N^2 / (N(N+1)/2) / V * sum_{i<=j} eps_ij [sigma_ij^12 (1/(9 rc^9) + J12) - sigma_ij^6 (1/(3 rc^3) + J6)]
    over all particle pairs including i == j (OpenMM counts n(n+1)/2 pairs within a (sigma, eps) class and n1*n2
    between classes); sigma_ij = (sigma_i + sigma_j)/2, eps_ij = sqrt(eps_i eps_j). J12 = J6 = 0 without switching.
    Pairs (i <= j) are partitioned by their group pair, so the pieces sum to the total exactly.
    With ``coefficient`` (OpenMM's C, E = C/V) the pieces keep these proportions but sum to C/V.
    """
    _, nb = find_nonbonded(system)
    if not nb.getUseDispersionCorrection():
        return {}
    rc = nb.getCutoffDistance().value_in_unit(u.nanometer)
    if nb.getUseSwitchingFunction():
        j12, j6 = _switch_integrals(rc, nb.getSwitchingDistance().value_in_unit(u.nanometer))
    else:
        j12 = j6 = 0.0
    c12 = 1.0 / (9.0 * rc**9) + j12
    c6 = 1.0 / (3.0 * rc**3) + j6
    n = nb.getNumParticles()
    ng = len(groups.names)
    # classes per group
    params = [nb.getParticleParameters(i) for i in range(n)]
    sig = np.array([p[1].value_in_unit(u.nanometer) for p in params])
    eps = np.array([p[2].value_in_unit(_E) for p in params])
    classes: dict = {}
    for i in range(n):
        classes.setdefault((sig[i], eps[i]), np.zeros(ng))[int(groups.atom_group[i])] += 1
    keys = list(classes)
    counts = np.array([classes[k] for k in keys])  # (n_class, ng)
    cs = np.array([k[0] for k in keys])
    ce = np.array([k[1] for k in keys])
    s_ij = 0.5 * (cs[:, None] + cs[None, :])
    e_ij = np.sqrt(ce[:, None] * ce[None, :])
    w = e_ij * (s_ij**12 * c12 - s_ij**6 * c6)  # (n_class, n_class)
    vol = abs(np.linalg.det(np.asarray(box_nm, float)))
    pref = 8.0 * math.pi * n * n / (n * (n + 1) / 2.0) / vol
    if coefficient is not None:
        # split by our pair sums, total = OpenMM's own value (see openmm_dispersion_coefficient)
        total = 0.5 * (counts.sum(1) @ w @ counts.sum(1) + np.sum(np.diag(w) * counts.sum(1)))
        if total == 0.0:
            # every pair weight is zero (e.g. all epsilon = 0): no dispersion correction to split
            if coefficient != 0.0:
                raise ValueError(f"OpenMM dispersion coefficient {coefficient} but all pair weights are zero")
            pref = 0.0
        else:
            pref = coefficient / vol / total
    out = {}
    for a in range(ng):
        na = counts[:, a]
        # pairs i<=j inside group a: same class n(n+1)/2, different classes n_c n_c' (c < c')
        same = np.sum(np.diag(w) * na * (na + 1) / 2.0)
        diff = 0.5 * (na @ w @ na - np.sum(np.diag(w) * na * na))
        out[(a, a)] = pref * (same + diff)
        for b in range(a + 1, ng):
            out[(a, b)] = pref * float(na @ w @ counts[:, b])
    return out


# ---------------------------------------------------------------------------------------------- evaluator


class _GroupedContexts:
    """Evaluate many channels separately: pack them into Contexts, one force group per channel (its forces summed)."""

    def __init__(self, system, items, platform, properties=None):
        self.slots = []  # (context_index, group, key)
        self.contexts = []
        plat = openmm.Platform.getPlatformByName(platform)
        for start in range(0, len(items), MAX_GROUPS):
            s = openmm.System()
            for i in range(system.getNumParticles()):
                s.addParticle(system.getParticleMass(i))
            s.setDefaultPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
            for g, (key, forces) in enumerate(items[start : start + MAX_GROUPS]):
                for force in forces:
                    force.setForceGroup(g)
                    s.addForce(force)
                self.slots.append((len(self.contexts), g, key))
            self.contexts.append(openmm.Context(s, openmm.VerletIntegrator(0.001), plat, dict(properties or {})))

    def evaluate(self, positions_nm, box_nm):
        vecs = [openmm.Vec3(*row) for row in np.asarray(box_nm, float)]
        pos = np.asarray(positions_nm, float) * u.nanometer
        for c in self.contexts:
            c.setPeriodicBoxVectors(*vecs)
            c.setPositions(pos)
        for ci, g, key in self.slots:
            st = self.contexts[ci].getState(getEnergy=True, getForces=True, groups={g})
            yield key, st.getPotentialEnergy().value_in_unit(_E), np.asarray(st.getForces(asNumpy=True).value_in_unit(_F))


class ReferenceChannelEvaluator:
    def __init__(self, system: openmm.System, decomposition: Decomposition, platform: str = "Reference",
                 pme_params=None, properties=None, channels=None):
        """``channels``: evaluate only these keys (others are left at 0 in the output); default all."""
        if decomposition.system is not system:
            raise ValueError("decomposition was built from a different System object")
        self.system = system
        self.decomposition = decomposition
        self.registry = decomposition.registry
        self.n = system.getNumParticles()
        wanted = set(self.registry.keys if channels is None else channels)
        for k in wanted:
            self.registry.index(k)
        forces = {k: f for k, f in channel_forces(decomposition, wanted).items()}
        self._direct = _GroupedContexts(system, list(forces.items()), platform, properties)
        self._elec_keys = tuple(k for k in self.registry.of_kind(ChannelKind.ELEC) if k in wanted)
        self._disp_keys = tuple(k for k in self.registry.of_kind(ChannelKind.LJ_DISP) if k in wanted)
        self._disp_coef = openmm_dispersion_coefficient(system) if self._disp_keys else None
        self._elec = ElecEngine(system, platform, pme_params, properties) if self._elec_keys else None
        from ..pme.polarization import group_charges

        self._q = group_charges(system, decomposition.groups)

    @property
    def pme_params(self):
        return self._elec.pme_params if self._elec else None

    def evaluate(self, positions_nm: np.ndarray, box_nm: np.ndarray) -> ChannelValues:
        reg = self.registry
        energy = np.zeros(len(reg))
        forces = np.zeros((len(reg), self.n, 3))
        for key, e, f in self._direct.evaluate(positions_nm, box_nm):
            i = reg.index(key)
            energy[i], forces[i] = e, f
        if self._elec is not None:
            self._elec.set_positions(positions_nm, box_nm)
            single = {}
            for key in self._elec_keys:
                for g in key.groups:
                    if g not in single:
                        single[g] = self._elec.energy_forces(self._q[g])
            for key in self._elec_keys:
                i = reg.index(key)
                if len(key.groups) == 1:
                    energy[i], forces[i] = single[key.groups[0]]
                else:
                    a, b = key.groups
                    e_ab, f_ab = self._elec.energy_forces(self._q[a] + self._q[b])
                    energy[i] = cross_from_energies(e_ab, single[a][0], single[b][0])
                    forces[i] = f_ab - single[a][1] - single[b][1]
        if self._disp_keys:
            g = self.decomposition.groups
            disp = dispersion_by_group_pair(self.system, g, box_nm, self._disp_coef)
            for key in self._disp_keys:
                idx = tuple(g.index(x) for x in key.groups)
                energy[reg.index(key)] = disp[idx if len(idx) == 2 else (idx[0], idx[0])]
        return ChannelValues(reg, energy, forces)


def original_energy_forces(system: openmm.System, positions_nm, box_nm, platform: str = "Reference"):
    """Total energy and forces of the original System on ``platform`` (the thing channels must add up to)."""
    s = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))
    ctx = openmm.Context(s, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName(platform))
    ctx.setPeriodicBoxVectors(*[openmm.Vec3(*row) for row in np.asarray(box_nm, float)])
    ctx.setPositions(np.asarray(positions_nm, float) * u.nanometer)
    st = ctx.getState(getEnergy=True, getForces=True)
    return st.getPotentialEnergy().value_in_unit(_E), np.asarray(st.getForces(asNumpy=True).value_in_unit(_F))
