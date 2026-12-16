"""Decompose an OpenMM System into channels; audit that every energy term is owned exactly once (plan Task 1).

Terms are identified by ``TermId = (force_index, term, component)``:

* bonded forces: ``(f, i, "")`` for bond / angle / torsion ``i``;
* NonbondedForce pair blocks: ``(f, (a, b), c)`` with group indices ``a <= b`` and ``c`` in
  ``"elec" | "rep" | "attr" | "disp"`` (``"disp"`` only with the dispersion correction on);
* NonbondedForce exceptions: ``(f, i, "excl")`` (the pair is excluded from its ELEC/LJ block; always present),
  ``(f, i, "elec")`` if chargeProd != 0, ``(f, i, "lj")`` if epsilon != 0.

The decomposer records assignments term -> channel. ``audit()`` re-enumerates the expected terms from the
System independently and checks each term is assigned exactly once, to the channel it must belong to.
Constraints are not energy terms and never appear (design §2).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import openmm

from ..errors import AuditError, CapabilityError, GroupError
from .channels import ChannelKey, ChannelKind, ChannelRegistry
from .groups import GroupMap

SUPPORTED = ("HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce", "NonbondedForce", "CMMotionRemover")
IGNORED = ("CMMotionRemover",)  # no energy
BAROSTATS = (
    "MonteCarloBarostat",
    "MonteCarloAnisotropicBarostat",
    "MonteCarloMembraneBarostat",
    "MonteCarloFlexibleBarostat",
)

TermId = tuple  # (force_index, term, component)

_BLOCK_KIND = {
    "elec": ChannelKind.ELEC,
    "rep": ChannelKind.LJ_REP,
    "attr": ChannelKind.LJ_ATTR,
    "disp": ChannelKind.LJ_DISP,
}
_EXC_KIND = {"excl": ChannelKind.ELEC, "elec": ChannelKind.EXC_ELEC, "lj": ChannelKind.EXC_LJ}
_BONDED_KIND = {
    "HarmonicBondForce": ChannelKind.BOND,
    "HarmonicAngleForce": ChannelKind.ANGLE,
    "PeriodicTorsionForce": ChannelKind.TORSION,
}


def _cls(force) -> str:
    return type(force).__name__


def check_capabilities(system: openmm.System) -> None:
    """Raise HDX-CAP-001 naming the first unsupported force / particle / setting (plan D4, D5)."""
    for i in range(system.getNumParticles()):
        if system.isVirtualSite(i):
            raise CapabilityError("HDX-CAP-001", f"particle {i} is a virtual site; virtual sites are not supported")
    n_nb = 0
    for fi, f in enumerate(system.getForces()):
        name = _cls(f)
        if name in BAROSTATS:
            raise CapabilityError(
                "HDX-CAP-001", f"force {fi} is {name}: phase 1 supports NVT only (plan D4); remove the barostat"
            )
        if name not in SUPPORTED:
            raise CapabilityError(
                "HDX-CAP-001", f"force {fi} ({name}, name={f.getName()!r}) is not supported in phase 1 (plan D5)"
            )
        if name == "NonbondedForce":
            n_nb += 1
            if f.getNonbondedMethod() != openmm.NonbondedForce.PME:
                raise CapabilityError(
                    "HDX-CAP-001",
                    f"force {fi} NonbondedForce: method {f.getNonbondedMethod()} is not PME (LJPME, cutoff, "
                    "Ewald and no-cutoff are not supported)",
                )
            if not f.getIncludeDirectSpace():
                # the probes and the auxiliary forces assume the full direct space (review 2026-12-15: cached Phi
                # and the four-energy Delta disagreed, even in sign)
                raise CapabilityError("HDX-CAP-001", f"force {fi} NonbondedForce: includeDirectSpace = False is not "
                                      "supported")
            if f.getNumParticleParameterOffsets() or f.getNumExceptionParameterOffsets():
                raise CapabilityError(
                    "HDX-CAP-001", f"force {fi} NonbondedForce already has parameter offsets; not supported"
                )
    if n_nb > 1:
        raise CapabilityError("HDX-CAP-001", f"{n_nb} NonbondedForces; exactly one is supported")


@dataclass(frozen=True)
class AuditReport:
    ok: bool
    n_terms: int
    missing: tuple = ()  # expected terms nobody owns
    duplicated: tuple = ()  # (term, [channels]) owned more than once
    wrong_channel: tuple = ()  # (term, assigned, expected)
    unexpected: tuple = ()  # assigned terms that do not exist in the System
    per_channel: dict = field(default_factory=dict)  # ChannelKey -> number of terms

    def summary(self) -> str:
        if self.ok:
            return f"OK: {self.n_terms} terms, each owned exactly once, {len(self.per_channel)} channels"
        parts = []
        for label, items in (
            ("missing", self.missing),
            ("duplicated", self.duplicated),
            ("wrong channel", self.wrong_channel),
            ("unexpected", self.unexpected),
        ):
            if items:
                shown = "; ".join(map(_fmt_item, items[:10]))
                parts.append(f"{len(items)} {label}: {shown}")
        return "FAILED: " + " | ".join(parts)

    def raise_if_failed(self) -> None:
        if not self.ok:
            raise AuditError("HDX-AUD-001", self.summary())


def _fmt_item(item) -> str:
    if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[0], tuple):
        return f"{item[0]} -> " + ", ".join(str(x) for x in item[1:])
    return str(item)


@dataclass(frozen=True)
class Decomposition:
    system: Any = field(repr=False)  # openmm.System (not copied; must not be modified afterwards)
    groups: GroupMap = field(repr=False)
    registry: ChannelRegistry = field(repr=False)
    assignments: tuple = field(repr=False)  # ((TermId, ChannelKey), ...)
    ignored_forces: tuple[str, ...] = ()
    nonbonded_index: int | None = None

    @property
    def term_owner(self) -> dict:
        """TermId -> ChannelKey (last wins if an assignment is duplicated; audit() reports that)."""
        return {t: k for t, k in self.assignments}

    def expected_terms(self) -> dict:
        """Independent enumeration of every energy term and the channel it must belong to."""
        return _expected_terms(self.system, self.groups)

    def audit(self) -> AuditReport:
        expected = self.expected_terms()
        owners: dict = {}
        for t, k in self.assignments:
            owners.setdefault(t, []).append(k)
        missing = tuple(t for t in expected if t not in owners)
        duplicated = tuple((t, *ks) for t, ks in owners.items() if len(ks) > 1)
        unexpected = tuple(t for t in owners if t not in expected)
        wrong = tuple(
            (t, k, expected[t]) for t, ks in owners.items() if t in expected for k in ks if k != expected[t]
        )
        per_channel = dict(Counter(k for _, k in self.assignments))
        ok = not (missing or duplicated or unexpected or wrong)
        return AuditReport(ok, len(expected), missing, duplicated, wrong, unexpected, per_channel)

    def terms_of(self, key: ChannelKey) -> list:
        return [t for t, k in self.assignments if k == key]


def _key(groups: GroupMap, kind: ChannelKind, atoms) -> ChannelKey:
    return ChannelKey(kind, groups.sort_groups(groups.names[groups.atom_group[a]] for a in atoms))


def _block_key(groups: GroupMap, kind: ChannelKind, a: int, b: int) -> ChannelKey:
    names = (groups.names[a],) if a == b else (groups.names[a], groups.names[b])
    return ChannelKey(kind, names)


def _expected_terms(system: openmm.System, groups: GroupMap) -> dict:
    exp: dict = {}
    ng = len(groups.names)
    for fi, f in enumerate(system.getForces()):
        name = _cls(f)
        if name in _BONDED_KIND:
            kind = _BONDED_KIND[name]
            if name == "HarmonicBondForce":
                n, get, na = f.getNumBonds(), f.getBondParameters, 2
            elif name == "HarmonicAngleForce":
                n, get, na = f.getNumAngles(), f.getAngleParameters, 3
            else:
                n, get, na = f.getNumTorsions(), f.getTorsionParameters, 4
            for i in range(n):
                exp[(fi, i, "")] = _key(groups, kind, get(i)[:na])
        elif name == "NonbondedForce":
            comps = ["elec", "rep", "attr"] + (["disp"] if f.getUseDispersionCorrection() else [])
            for a in range(ng):
                for b in range(a, ng):
                    for c in comps:
                        exp[(fi, (a, b), c)] = _block_key(groups, _BLOCK_KIND[c], a, b)
            for i in range(f.getNumExceptions()):
                p1, p2, qq, sig, eps = f.getExceptionParameters(i)
                ga, gb = sorted((int(groups.atom_group[p1]), int(groups.atom_group[p2])))
                exp[(fi, i, "excl")] = _block_key(groups, ChannelKind.ELEC, ga, gb)
                if qq.value_in_unit(openmm.unit.elementary_charge**2) != 0.0:
                    exp[(fi, i, "elec")] = _key(groups, ChannelKind.EXC_ELEC, (p1, p2))
                if eps.value_in_unit(openmm.unit.kilojoule_per_mole) != 0.0:
                    exp[(fi, i, "lj")] = _key(groups, ChannelKind.EXC_LJ, (p1, p2))
    return exp


def _channel_sort_key(groups: GroupMap):
    return lambda k: (k.kind.value, tuple(groups.index(g) for g in k.groups))


def decompose_system(system: openmm.System, groups: GroupMap) -> Decomposition:
    if system.getNumParticles() != groups.n_atoms:
        raise GroupError(
            "HDX-GRP-001", f"GroupMap has {groups.n_atoms} atoms but the System has {system.getNumParticles()}"
        )
    check_capabilities(system)
    assignments = []
    ignored = []
    nb_index = None
    ng = len(groups.names)
    for fi, f in enumerate(system.getForces()):
        name = _cls(f)
        if name in IGNORED:
            ignored.append(name)
        elif name in _BONDED_KIND:
            kind = _BONDED_KIND[name]
            if name == "HarmonicBondForce":
                for i in range(f.getNumBonds()):
                    p = f.getBondParameters(i)
                    assignments.append(((fi, i, ""), _key(groups, kind, p[:2])))
            elif name == "HarmonicAngleForce":
                for i in range(f.getNumAngles()):
                    p = f.getAngleParameters(i)
                    assignments.append(((fi, i, ""), _key(groups, kind, p[:3])))
            else:
                for i in range(f.getNumTorsions()):
                    p = f.getTorsionParameters(i)
                    assignments.append(((fi, i, ""), _key(groups, kind, p[:4])))
        elif name == "NonbondedForce":
            nb_index = fi
            comps = ["elec", "rep", "attr"] + (["disp"] if f.getUseDispersionCorrection() else [])
            for a in range(ng):
                for b in range(a, ng):
                    for c in comps:
                        assignments.append(((fi, (a, b), c), _block_key(groups, _BLOCK_KIND[c], a, b)))
            for i in range(f.getNumExceptions()):
                p1, p2, qq, sig, eps = f.getExceptionParameters(i)
                ga, gb = sorted((int(groups.atom_group[p1]), int(groups.atom_group[p2])))
                assignments.append(((fi, i, "excl"), _block_key(groups, ChannelKind.ELEC, ga, gb)))
                if qq.value_in_unit(openmm.unit.elementary_charge**2) != 0.0:
                    assignments.append(((fi, i, "elec"), _key(groups, ChannelKind.EXC_ELEC, (p1, p2))))
                if eps.value_in_unit(openmm.unit.kilojoule_per_mole) != 0.0:
                    assignments.append(((fi, i, "lj"), _key(groups, ChannelKind.EXC_LJ, (p1, p2))))
    keys = sorted({k for _, k in assignments}, key=_channel_sort_key(groups))
    return Decomposition(system, groups, ChannelRegistry(keys), tuple(assignments), tuple(ignored), nb_index)
