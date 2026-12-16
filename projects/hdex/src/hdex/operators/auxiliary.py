"""Auxiliary Hamiltonians with independently scaled channels (plan Task 3, design §2.1–§2.2).

U_theta(x) = U_0(x) + theta^T Phi(x), Phi_alpha = energy of active channel alpha. theta_alpha = -1 switches the
channel off; the feasible domain must stay away from full decoupling (design §2.2), bounds come from the user.

How channels enter the System (global parameter ``hdex_theta_<k>`` for active channel k):

* BOND / ANGLE / TORSION / EXC_LJ: a Custom force copying the channel's terms, energy multiplied by theta_k.
* LJ_REP / LJ_ATTR: CustomNonbondedForce, interaction group (a, b), same cutoff / switching, exceptions excluded,
  no long-range correction, energy multiplied by theta_k.
  For all of these Phi_k is the energy parameter derivative dU/d(theta_k).
* ELEC / EXC_ELEC: rank-1 only (REST2-like baseline): charges of a scaled group a are multiplied by s_a through
  ``addParticleParameterOffset`` on the original NonbondedForce; exceptions through ``addExceptionParameterOffset``.
  In the linear family this is theta_aa = s_a^2 - 1, theta_ab = s_a s_b - 1 (s = 1 for unscaled groups), for ELEC
  and EXC_ELEC alike (checked numerically 2026-12-13: E(s q_a + q_b) = E(q) + (s^2-1)E(q_a) + (s-1) q_a^T K q_b).
  NonbondedForce has no energy parameter derivatives in OpenMM 8.5.2, so Phi for these channels is computed by a
  probe on the same platform (polarization identity, Task 2) — the one place where Phi is not a parameter
  derivative (docs/AUDIT_2026-12-15.md §4).
  An independent (non-factorized) cross block, e.g. only ELEC[P,L], needs Cross-PME (Task 4) -> HDX-CAP-002.
* LJ_DISP is never active (constant in NVT; cancels in exchange).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import openmm
import openmm.unit as u

from ..errors import CapabilityError, DomainError
from ..ir.channels import ChannelKey, ChannelKind
from ..ir.decompose import Decomposition
from ..pme.polarization import MultiElecEngine, find_nonbonded, group_charges
from .reference import MIX, WCA_ATTR, WCA_REP, ReferenceChannelEvaluator, coulomb_constant

_E = u.kilojoule_per_mole

ELEC_FAMILY = (ChannelKind.ELEC, ChannelKind.EXC_ELEC)
CONSISTENCY_RTOL = 1e-12  # pure arithmetic: theta of the ELEC family must come from one set of scales


@dataclass(frozen=True)
class FeasibleDomain:
    lower: np.ndarray  # float64[n_active]
    upper: np.ndarray
    A: np.ndarray | None = None  # coupling constraints A theta <= b (design §2.2)
    b: np.ndarray | None = None

    def __post_init__(self):
        object.__setattr__(self, "lower", np.asarray(self.lower, float))
        object.__setattr__(self, "upper", np.asarray(self.upper, float))
        if self.A is not None:
            object.__setattr__(self, "A", np.atleast_2d(np.asarray(self.A, float)))
            object.__setattr__(self, "b", np.asarray(self.b, float))

    def violations(self, theta: np.ndarray) -> list[str]:
        theta = np.asarray(theta, float)
        out = []
        if theta.shape != self.lower.shape:
            return [f"theta has shape {theta.shape}, domain has {self.lower.shape}"]
        for i in np.flatnonzero(~(theta >= self.lower)):
            out.append(f"theta[{i}] = {theta[i]} < lower {self.lower[i]}")
        for i in np.flatnonzero(~(theta <= self.upper)):
            out.append(f"theta[{i}] = {theta[i]} > upper {self.upper[i]}")
        if self.A is not None:
            r = self.A @ theta - self.b
            for i in np.flatnonzero(~(r <= 0)):
                out.append(f"coupling constraint {i}: A theta - b = {r[i]} > 0")
        return out

    def contains(self, theta: np.ndarray) -> bool:
        return not self.violations(theta)


@dataclass(frozen=True)
class AuxiliaryState:
    state_id: int
    theta: np.ndarray  # float64[n_active]; all zero = physical state
    operator_version: int = 0
    bias_version: int = 0

    def __post_init__(self):
        t = np.array(self.theta, dtype=float)
        t.setflags(write=False)
        object.__setattr__(self, "theta", t)

    @property
    def is_physical(self) -> bool:
        return bool(np.all(self.theta == 0.0))


def _param(k: int) -> str:
    return f"hdex_theta_{k}"


# ------------------------------------------------------------------------------------------------ force builders


def _scaled_bonded(src, terms, pname):
    name = type(src).__name__
    if name == "HarmonicBondForce":
        f = openmm.CustomBondForce(f"{pname}*0.5*k*(r-r0)^2")
        f.addPerBondParameter("r0")
        f.addPerBondParameter("k")
        for i in terms:
            p1, p2, r0, k = src.getBondParameters(i)
            f.addBond(p1, p2, [r0, k])
    elif name == "HarmonicAngleForce":
        f = openmm.CustomAngleForce(f"{pname}*0.5*k*(theta-theta0)^2")
        f.addPerAngleParameter("theta0")
        f.addPerAngleParameter("k")
        for i in terms:
            p1, p2, p3, t0, k = src.getAngleParameters(i)
            f.addAngle(p1, p2, p3, [t0, k])
    elif name == "PeriodicTorsionForce":
        f = openmm.CustomTorsionForce(f"{pname}*k*(1+cos(n*theta-phase))")
        f.addPerTorsionParameter("n")
        f.addPerTorsionParameter("phase")
        f.addPerTorsionParameter("k")
        for i in terms:
            p1, p2, p3, p4, n, ph, k = src.getTorsionParameters(i)
            f.addTorsion(p1, p2, p3, p4, [n, ph, k])
    else:
        raise TypeError(name)
    f.setUsesPeriodicBoundaryConditions(src.usesPeriodicBoundaryConditions())
    return f


def _scaled_exc_lj(nb, exc, pname):
    f = openmm.CustomBondForce(f"{pname}*4*eps*((sig/r)^12-(sig/r)^6)")
    f.addPerBondParameter("sig")
    f.addPerBondParameter("eps")
    f.setUsesPeriodicBoundaryConditions(nb.getExceptionsUsePeriodicBoundaryConditions())
    for i in exc:
        p1, p2, qq, sig, eps = nb.getExceptionParameters(i)
        f.addBond(p1, p2, [sig, eps])
    return f


def _free_force_groups(system: openmm.System, n: int) -> list[int]:
    """n force groups (highest first) that no force of ``system`` uses, NonbondedForce reciprocal groups included;
    each Cross-PME block needs its own group so the probe readout sees only that block (review 2026-12-15)."""
    used = set()
    for f in system.getForces():
        used.add(f.getForceGroup())
        if isinstance(f, openmm.NonbondedForce) and f.getReciprocalSpaceForceGroup() >= 0:
            used.add(f.getReciprocalSpaceForceGroup())
    free = [g for g in range(31, -1, -1) if g not in used]
    if len(free) < n:
        raise CapabilityError("HDX-CAP-001", f"{n} Cross-PME blocks need {n} unused force groups; only {len(free)} free")
    return free[:n]


def _scaled_exc_elec(nb, exc, pname):
    f = openmm.CustomBondForce(f"{pname}*{coulomb_constant()!r}*qq/r")
    f.addPerBondParameter("qq")
    f.setUsesPeriodicBoundaryConditions(nb.getExceptionsUsePeriodicBoundaryConditions())
    for i in exc:
        p1, p2, qq, sig, eps = nb.getExceptionParameters(i)
        f.addBond(p1, p2, [qq])
    return f


def _scaled_lj_block(nb, part, set_a, set_b, pname):
    body, defs = {"rep": WCA_REP, "attr": WCA_ATTR}[part].split(";", 1)
    f = openmm.CustomNonbondedForce(f"{pname}*({body});{defs}{MIX}")
    f.addPerParticleParameter("sigma")
    f.addPerParticleParameter("eps")
    f.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffPeriodic)
    f.setCutoffDistance(nb.getCutoffDistance())
    f.setUseSwitchingFunction(nb.getUseSwitchingFunction())
    if nb.getUseSwitchingFunction():
        f.setSwitchingDistance(nb.getSwitchingDistance())
    f.setUseLongRangeCorrection(False)
    for i in range(nb.getNumParticles()):
        _, sig, eps = nb.getParticleParameters(i)
        f.addParticle([sig, eps])
    for i in range(nb.getNumExceptions()):
        p1, p2, *_ = nb.getExceptionParameters(i)
        f.addExclusion(p1, p2)
    f.addInteractionGroup([int(x) for x in set_a], [int(x) for x in set_b])
    return f


# ------------------------------------------------------------------------------------------------ builder


def _complete_elec_family(decomposition: Decomposition, active: Sequence[ChannelKey], cross_pme: bool):
    """Split the active electrostatic channels.

    * rank-1: scaled groups S = {a : ELEC[a] active}; every ELEC / EXC_ELEC channel touching S is implied.
    * independent EXC_ELEC[...] not touching S: a plain scaled CustomBondForce.
    * independent ELEC[a,b] not touching S: non-factorized cross block -> Cross-PME (Task 4) if ``cross_pme``,
      else HDX-CAP-002. A cross block touching a rank-1 scaled group is HDX-CAP-002 in phase 1.
    Returns (scaled groups, implied keys, free EXC_ELEC keys, cross keys).
    """
    reg = decomposition.registry
    scaled = [k.groups[0] for k in active if k.kind is ChannelKind.ELEC and len(k.groups) == 1]
    implied = [k for k in reg if k.kind in ELEC_FAMILY and any(g in scaled for g in k.groups)]
    stray = [k for k in active if k.kind in ELEC_FAMILY and k not in implied]
    free_exc = [k for k in stray if k.kind is ChannelKind.EXC_ELEC]
    cross = [k for k in stray if k.kind is ChannelKind.ELEC]
    if cross and not cross_pme:
        raise CapabilityError(
            "HDX-CAP-002",
            "non-factorized electrostatic channels " + ", ".join(map(str, cross)) + " need Cross-PME "
            "(build_auxiliary_system(..., cross_pme=True), plan Task 4); without it only rank-1 charge scaling: "
            "activate ELEC[a] for the scaled group a and the builder adds every ELEC/EXC_ELEC channel touching a",
        )
    return scaled, implied, free_exc, cross


def build_auxiliary_system(system: openmm.System, decomposition: Decomposition, active: Sequence[ChannelKey],
                           domain: FeasibleDomain | None = None, cross_pme: bool = False,
                           platform: str = "CUDA", _cross_defect: int = 0, cross_fft: str = "single"
                           ) -> "AuxiliarySystem":
    """``active`` lists the channels to scale. For rank-1 electrostatics list ELEC[a]; the builder adds every
    ELEC / EXC_ELEC channel touching a (``AuxiliarySystem.active`` is the completed, ordered list). ``domain`` is
    over that completed list; it may be None only to build (``set_state`` then needs one).

    ``cross_pme=True``: independent ELEC[a,b] cross blocks go to the GPU Cross-PME module (one MOLINKForce per block,
    force groups 31, 30, ...); the host NonbondedForce gets its PME parameters pinned to what ``platform`` chooses,
    and the module uses the same ones."""
    if decomposition.system is not system:
        raise ValueError("decomposition was built from a different System object")
    reg = decomposition.registry
    active = list(dict.fromkeys(active))
    for k in active:
        reg.index(k)
        if k.kind is ChannelKind.LJ_DISP:
            raise CapabilityError("HDX-CAP-001", f"{k} is a constant in NVT and cannot be an active channel")
    scaled, implied, free_exc, cross = _complete_elec_family(decomposition, active, cross_pme)
    for k in cross:
        if any(g in scaled for g in k.groups):
            raise CapabilityError("HDX-CAP-002", f"{k}: a Cross-PME block cannot touch a rank-1 scaled group in phase 1")
    others = [k for k in active if k.kind not in ELEC_FAMILY]
    keep = set(others) | set(implied) | set(free_exc) | set(cross)
    full = [k for k in reg if k in keep]  # registry order
    return AuxiliarySystem(system, decomposition, tuple(full), tuple(scaled), domain, tuple(free_exc), tuple(cross),
                           platform, _cross_defect, cross_fft)


class AuxiliarySystem:
    def __init__(self, system, decomposition, active, scaled_groups, domain, free_exc=(), cross=(), platform="CUDA",
                 _cross_defect=0, cross_fft="single"):
        self.original = system
        self.decomposition = decomposition
        self.active: tuple[ChannelKey, ...] = active
        self.scaled_groups: tuple[str, ...] = scaled_groups
        self.free_exc: tuple[ChannelKey, ...] = free_exc
        self.cross: tuple[ChannelKey, ...] = cross
        self.platform = platform
        self.domain = domain
        self.pme_params = None
        self._cross_info: dict = {}  # key -> (theta param, probe param, force group)
        self._cross_defect = _cross_defect  # tests only (defect injection in the Cross-PME module)
        if cross_fft not in ("double", "single"):
            raise ValueError(f"cross_fft must be 'double' or 'single', got {cross_fft!r}")
        self.cross_fft = cross_fft
        if domain is not None and domain.lower.shape != (len(active),):
            raise DomainError("HDX-DOM-001", f"domain has {domain.lower.size} entries, active channels {len(active)}")
        if domain is not None and np.any(domain.lower <= -1.0):
            bad = [str(active[i]) for i in np.flatnonzero(domain.lower <= -1.0)]
            raise DomainError("HDX-DOM-001", f"lower bound reaches full decoupling (theta <= -1) for {bad} (design §2.2)")
        self.system = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))
        self._param_names: dict[ChannelKey, str] = {}
        self._build()
        self._probes: dict = {}
        self._current: dict = {}

    # -------------------------------------------------------------- build
    def _build(self):
        d = self.decomposition
        s = self.system
        nbi, nb = find_nonbonded(s)
        by_key: dict = {}
        for t, k in d.assignments:
            by_key.setdefault(k, []).append(t)
        family = set(self._implied_keys())
        for idx, k in enumerate(self.active):
            if k in family or k in self.cross:
                continue
            pname = _param(idx)
            self._param_names[k] = pname
            terms = by_key[k]
            if k.kind in (ChannelKind.BOND, ChannelKind.ANGLE, ChannelKind.TORSION):
                # one scaled copy per source force (term indices are local to their force; review 2026-12-15);
                # the copies share the global parameter, OpenMM sums their parameter derivatives
                per_force: dict = {}
                for t in terms:
                    per_force.setdefault(t[0], []).append(t[1])
                for fi, idx in sorted(per_force.items()):
                    f = _scaled_bonded(s.getForce(fi), idx, pname)
                    f.addGlobalParameter(pname, 0.0)
                    f.addEnergyParameterDerivative(pname)
                    f.setName(f"hdex:{k}:f{fi}")
                    s.addForce(f)
                continue
            elif k.kind is ChannelKind.EXC_LJ:
                f = _scaled_exc_lj(nb, [t[1] for t in terms], pname)
            elif k.kind is ChannelKind.EXC_ELEC:
                f = _scaled_exc_elec(nb, [t[1] for t in terms], pname)
            elif k.kind in (ChannelKind.LJ_REP, ChannelKind.LJ_ATTR):
                (t,) = terms
                a, b = t[1]
                f = _scaled_lj_block(nb, "rep" if k.kind is ChannelKind.LJ_REP else "attr",
                                     d.groups.atoms(d.groups.names[a]), d.groups.atoms(d.groups.names[b]), pname)
            else:
                raise CapabilityError("HDX-CAP-001", f"channel {k} cannot be active")
            f.addGlobalParameter(pname, 0.0)
            f.addEnergyParameterDerivative(pname)
            f.setName(f"hdex:{k}")
            s.addForce(f)
        # independent cross blocks: GPU Cross-PME module, PME parameters pinned on host and module
        if self.cross:
            from ..pme.cross_pme import make_cross_pme_force
            from ..pme.polarization import pme_parameters_in_context

            self.pme_params = pme_parameters_in_context(self.original, self.platform)
            alpha, nx, ny, nz = self.pme_params
            nb.setPMEParameters(alpha, nx, ny, nz)
            box = np.array([[v.value_in_unit(u.nanometer) for v in vec] for vec in s.getDefaultPeriodicBoxVectors()])
            g = d.groups
            free = _free_force_groups(s, len(self.cross))
            for n_cross, k in enumerate(self.cross):
                idx = self.index(k)
                tname, pname, fg = _param(idx), f"hdex_xpme_probe_{idx}", free[n_cross]
                f = make_cross_pme_force(s, g.atom_group, g.index(k.groups[0]), g.index(k.groups[1]), self.pme_params,
                                         box, tname, pname, fg, defect=self._cross_defect, fft=self.cross_fft)
                s.addForce(f)
                self._cross_info[k] = (tname, pname, fg)
        # rank-1 electrostatics via offsets on the original NonbondedForce
        self._elec_params = {}
        if self.scaled_groups:
            g = d.groups
            for a in self.scaled_groups:
                self._elec_params[("ds", a)] = f"hdex_ds_{a}"
                self._elec_params[("ds2", a)] = f"hdex_ds2_{a}"
                nb.addGlobalParameter(f"hdex_ds_{a}", 0.0)
                nb.addGlobalParameter(f"hdex_ds2_{a}", 0.0)
            for a, b in itertools.combinations(self.scaled_groups, 2):
                self._elec_params[("dprod", a, b)] = f"hdex_dprod_{a}_{b}"
                nb.addGlobalParameter(f"hdex_dprod_{a}_{b}", 0.0)
            ag = g.atom_group
            scaled_idx = {g.index(a): a for a in self.scaled_groups}
            for i in range(nb.getNumParticles()):
                gi = int(ag[i])
                if gi in scaled_idx:
                    q, _, _ = nb.getParticleParameters(i)
                    if q.value_in_unit(u.elementary_charge) != 0.0:
                        nb.addParticleParameterOffset(f"hdex_ds_{scaled_idx[gi]}", i, q, 0.0, 0.0)
            for i in range(nb.getNumExceptions()):
                p1, p2, qq, _, _ = nb.getExceptionParameters(i)
                if qq.value_in_unit(u.elementary_charge**2) == 0.0:
                    continue
                a1, a2 = scaled_idx.get(int(ag[p1])), scaled_idx.get(int(ag[p2]))
                if a1 is None and a2 is None:
                    continue
                if a1 is not None and a1 == a2:
                    nb.addExceptionParameterOffset(f"hdex_ds2_{a1}", i, qq, 0.0, 0.0)
                    continue
                for a in (a1, a2):
                    if a is not None:
                        nb.addExceptionParameterOffset(f"hdex_ds_{a}", i, qq, 0.0, 0.0)
                if a1 is not None and a2 is not None:
                    x, y = sorted((a1, a2), key=self.scaled_groups.index)
                    nb.addExceptionParameterOffset(f"hdex_dprod_{x}_{y}", i, qq, 0.0, 0.0)

    def _implied_keys(self):
        return [k for k in self.active if k.kind in ELEC_FAMILY and any(g in self.scaled_groups for g in k.groups)]

    # -------------------------------------------------------------- theta helpers
    def index(self, key: ChannelKey) -> int:
        return self.active.index(key)

    def theta_from(self, elec_scales: dict | None = None, values: dict | None = None) -> np.ndarray:
        """theta over ``active`` from rank-1 charge scales {group: s} and direct values {ChannelKey: theta}."""
        theta = np.zeros(len(self.active))
        s = {a: 1.0 for a in self.decomposition.groups.names}
        for a, v in (elec_scales or {}).items():
            if a not in self.scaled_groups:
                raise CapabilityError("HDX-CAP-002", f"group {a!r} has no active ELEC[{a}] channel")
            s[a] = float(v)
        family = set(self._implied_keys())
        for i, k in enumerate(self.active):
            if k in family:
                if len(k.groups) == 1:
                    theta[i] = s[k.groups[0]] ** 2 - 1.0
                else:
                    theta[i] = s[k.groups[0]] * s[k.groups[1]] - 1.0
        for k, v in (values or {}).items():
            if k in family:
                raise CapabilityError("HDX-CAP-002", f"{k}: rank-1 electrostatics are set through elec_scales")
            theta[self.index(k)] = float(v)
        return theta

    def elec_scales(self, theta: np.ndarray) -> dict[str, float]:
        """Recover {group: s} from theta and check the ELEC family is rank-1 consistent (else HDX-CAP-002)."""
        theta = np.asarray(theta, float)
        s = {a: 1.0 for a in self.decomposition.groups.names}
        for a in self.scaled_groups:
            t = theta[self.index(ChannelKey(ChannelKind.ELEC, (a,)))]
            if t <= -1.0:
                raise DomainError("HDX-DOM-001", f"ELEC[{a}] theta {t} <= -1 (charges of {a} switched off)")
            s[a] = math.sqrt(1.0 + t)
        bad = []
        family = set(self._implied_keys())
        for i, k in enumerate(self.active):
            if k not in family:
                continue
            want = s[k.groups[0]] ** 2 - 1.0 if len(k.groups) == 1 else s[k.groups[0]] * s[k.groups[1]] - 1.0
            if abs(theta[i] - want) > CONSISTENCY_RTOL * max(1.0, abs(want)):
                bad.append(f"{k}: theta {theta[i]} but rank-1 scales give {want}")
        if bad:
            raise CapabilityError("HDX-CAP-002", "electrostatic theta is not rank-1 (needs Cross-PME, Task 4): "
                                  + "; ".join(bad))
        return s

    # -------------------------------------------------------------- context API
    def set_state(self, context: openmm.Context, state: AuxiliaryState) -> None:
        if self.domain is None:
            raise DomainError("HDX-DOM-001", "no feasible domain given; cannot set a state")
        v = self.domain.violations(state.theta)
        if v:
            raise DomainError("HDX-DOM-001", f"state {state.state_id}: " + "; ".join(v))
        s = self.elec_scales(state.theta)
        for k, pname in self._param_names.items():
            context.setParameter(pname, float(state.theta[self.index(k)]))
        for k, (tname, _, _) in self._cross_info.items():
            context.setParameter(tname, float(state.theta[self.index(k)]))
        for key, pname in self._elec_params.items():
            if key[0] == "ds":
                val = s[key[1]] - 1.0
            elif key[0] == "ds2":
                val = s[key[1]] ** 2 - 1.0
            else:
                val = (s[key[1]] - 1.0) * (s[key[2]] - 1.0)
            context.setParameter(pname, val)
        self._current[id(context)] = state

    def current_state(self, context: openmm.Context) -> AuxiliaryState | None:
        return self._current.get(id(context))

    def _probe(self, platform: openmm.Platform, properties: dict):
        name = platform.getName()
        if name not in self._probes:
            family = self._implied_keys()
            elec_keys = [k for k in family if k.kind is ChannelKind.ELEC]
            exc_keys = [k for k in family if k.kind is ChannelKind.EXC_ELEC]
            ev = None
            if exc_keys:
                ev = ReferenceChannelEvaluator(self.original, self.decomposition, platform=name,
                                               properties=properties, channels=exc_keys)
            q = group_charges(self.original, self.decomposition.groups)
            vectors = {}
            for k in elec_keys:
                for g in k.groups:
                    vectors.setdefault((g,), q[g])
                if len(k.groups) == 2:
                    vectors[k.groups] = q[k.groups[0]] + q[k.groups[1]]
            eng = MultiElecEngine(self.original, vectors, name, None, properties) if elec_keys else None
            self._probes[name] = (ev, eng, q, elec_keys, exc_keys)
        return self._probes[name]

    def phi(self, context: openmm.Context) -> np.ndarray:
        """Phi(x) over ``active`` at the context's current coordinates and box (float64[n_active])."""
        out = np.zeros(len(self.active))
        if self._param_names:
            st = context.getState(getParameterDerivatives=True)
            der = st.getEnergyParameterDerivatives()
            for k, pname in self._param_names.items():
                out[self.index(k)] = der[pname]
        for k, (_, pname, fg) in self._cross_info.items():
            context.setParameter(pname, 1.0)
            try:
                e = context.getState(getEnergy=True, groups={fg}).getPotentialEnergy().value_in_unit(_E)
            finally:
                context.setParameter(pname, 0.0)
            out[self.index(k)] = e
        if self.scaled_groups:
            st = context.getState(getPositions=True)
            pos = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
            box = np.array(st.getPeriodicBoxVectors().value_in_unit(u.nanometer))
            plat = context.getPlatform()
            props = {p: plat.getPropertyValue(context, p) for p in plat.getPropertyNames()
                     if p in ("Precision", "DeviceIndex", "CudaDeviceIndex", "CudaPrecision", "OpenCLPrecision")}
            ev, eng, q, elec_keys, exc_keys = self._probe(plat, props)
            if exc_keys:
                cv = ev.evaluate(pos, box)
                for k in exc_keys:
                    out[self.index(k)] = cv.of(k)[0]
            if elec_keys:
                e = eng.energies(pos, box)
                for k in elec_keys:
                    if len(k.groups) == 1:
                        out[self.index(k)] = e[k.groups]
                    else:
                        a, b = k.groups
                        out[self.index(k)] = e[k.groups] - e[(a,)] - e[(b,)]
        return out
