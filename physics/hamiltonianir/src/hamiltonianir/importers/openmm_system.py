"""Import a serialized OpenMM System as a schema-v0.2 host system (ADR-005).

v0.1 scope, everything else is REFUSED (HI-CAP-001), never approximated:
HarmonicBondForce, HarmonicAngleForce, PeriodicTorsionForce and a
NoCutoff NonbondedForce (with exceptions), vacuum, no virtual sites.
CMMotionRemover carries no energy and is ignored (reported). Constraints
are reported but do not enter the energy (OpenMM leaves constrained bonds
out of HarmonicBondForce, so single-point energies still agree).

The Coulomb constant of the source engine is measured once from a
two-charge Reference context and declared in the document
(`coulomb_constant`), so an imported model keeps its engine's k_e.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hamiltonianir.errors import UnsupportedFeatureError

try:
    import openmm
    import openmm.app as app
    import openmm.unit as unit
except ImportError as _exc:  # pragma: no cover - env-dependent
    raise ImportError("the OpenMM importer requires the openmm package") \
        from _exc

__all__ = ["import_openmm_system", "from_openmm", "openmm_coulomb_constant",
           "SUPPORTED_FORCES", "IGNORED_FORCES"]

SUPPORTED_FORCES = frozenset({"HarmonicBondForce", "HarmonicAngleForce",
                              "PeriodicTorsionForce", "NonbondedForce"})
IGNORED_FORCES = frozenset({"CMMotionRemover"})  # no energy contribution

_K_E: float | None = None


def openmm_coulomb_constant() -> float:
    """k_e actually used by this OpenMM build (kJ nm / mol / e^2): energy
    of two unit charges 1 nm apart, NoCutoff, Reference platform."""
    global _K_E
    if _K_E is None:
        s = openmm.System()
        s.addParticle(1.0)
        s.addParticle(1.0)
        nb = openmm.NonbondedForce()
        nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
        nb.addParticle(1.0, 0.1, 0.0)
        nb.addParticle(1.0, 0.1, 0.0)
        s.addForce(nb)
        ctx = openmm.Context(s, openmm.VerletIntegrator(0.001),
                             openmm.Platform.getPlatformByName("Reference"))
        ctx.setPositions([openmm.Vec3(0, 0, 0), openmm.Vec3(1, 0, 0)])
        _K_E = ctx.getState(getEnergy=True).getPotentialEnergy() \
            .value_in_unit(unit.kilojoule_per_mole)
        del ctx
    return _K_E


def _refuse(msg: str, **context) -> UnsupportedFeatureError:
    return UnsupportedFeatureError(f"OpenMM import (ADR-005 v0.1): {msg}",
                                   code="HI-CAP-001", context=context)


def _read_structure(path: Path):
    if path.suffix.lower() in (".cif", ".pdbx", ".mmcif"):
        f = app.PDBxFile(str(path))
    elif path.suffix.lower() == ".pdb":
        f = app.PDBFile(str(path))
    else:
        raise _refuse(f"unsupported structure format {path.suffix!r}")
    pos = np.asarray(f.getPositions(asNumpy=True)
                     .value_in_unit(unit.nanometer), dtype=np.float64)
    return f.topology, pos


def _v(q, u) -> float:
    return float(q.value_in_unit(u)) if hasattr(q, "value_in_unit") \
        else float(q)


def import_openmm_system(system_xml: str | Path, structure: str | Path,
                         name: str | None = None,
                         periodic: bool | None = None):
    """File entry point: serialized System XML + structure (cif/pdb) for
    topology and coordinates. Returns (doc_dict, positions_nm, report).
    periodic: see from_openmm."""
    system_xml, structure = Path(system_xml), Path(structure)
    system = openmm.XmlSerializer.deserialize(system_xml.read_text())
    topology, positions = _read_structure(structure)
    doc, positions, report = from_openmm(system, topology, positions,
                                         name=name or system_xml.stem,
                                         periodic=periodic)
    report["source_system"] = str(system_xml)
    report["source_structure"] = str(structure)
    return doc, positions, report


def from_openmm(system, topology, positions_nm, name: str = "imported",
                periodic: bool | None = None):
    """Returns (doc_dict, positions_nm, report).

    doc_dict is a schema-v0.2 PhysicalSystemDoc dict; particle ids are
    "a00000".. in OpenMM particle order (the canonical sort keeps it);
    report lists ignored forces and the constraint count.

    periodic (ADR-008, 2026-12-07): None = as the System says
    (usesPeriodicBoundaryConditions). A periodic system is imported only
    when it has no energy term: every force is ignored or a NonbondedForce
    whose parameters are all zero (the MD side of a machine-learned
    force_provider, which may carry one only for OpenMM's neighbor list),
    with an orthorhombic default box. True declares a force-free System
    periodic (OpenMM reports PBC only through its forces)."""
    positions = np.asarray(positions_nm, dtype=np.float64)
    n = system.getNumParticles()
    if topology.getNumAtoms() != n or positions.shape != (n, 3):
        raise _refuse(f"structure has {topology.getNumAtoms()} atoms, "
                      f"system has {n} particles")
    uses_pbc = system.usesPeriodicBoundaryConditions()
    if periodic is False and uses_pbc:
        raise _refuse("periodic=False but the System uses periodic "
                      "boundary conditions")
    if uses_pbc or periodic:
        return _from_openmm_periodic(system, topology, positions, name)
    vsites = [i for i in range(n) if system.isVirtualSite(i)]
    if vsites:
        raise _refuse(f"{len(vsites)} virtual sites", first=vsites[0])

    ids = [f"a{i:05d}" for i in range(n)]
    forces = [system.getForce(k) for k in range(system.getNumForces())]
    kinds = [type(f).__name__ for f in forces]
    bad = sorted({k for k in kinds
                  if k not in SUPPORTED_FORCES | IGNORED_FORCES})
    if bad:
        raise _refuse(f"unsupported forces {bad}", forces=bad)
    nonbonded = [f for f in forces if isinstance(f, openmm.NonbondedForce)]
    if len(nonbonded) > 1:
        raise _refuse("more than one NonbondedForce")

    charges = np.zeros(n)
    sigmas = epsilons = None
    terms: list[dict] = []
    parameters: list[dict] = []
    counters: dict[str, int] = {}

    def term_name(kind: str) -> str:
        counters[kind] = counters.get(kind, 0) + 1
        return f"{kind}_{counters[kind]}"

    for f in forces:
        if isinstance(f, openmm.HarmonicBondForce):
            rows, vals = [], []
            for b in range(f.getNumBonds()):
                i, j, r0, k = f.getBondParameters(b)
                rows.append([ids[i], ids[j]])
                vals.append([_v(k, unit.kilojoule_per_mole / unit.nanometer**2),
                             _v(r0, unit.nanometer)])
            if rows:
                terms.append(_table_term(
                    term_name("bonds"), "harmonic_bond_table",
                    [("k", "kJ/mol/nm**2"), ("r0", "nm")], rows, vals))
        elif isinstance(f, openmm.HarmonicAngleForce):
            rows, vals = [], []
            for a in range(f.getNumAngles()):
                i, j, k_, th0, k = f.getAngleParameters(a)
                rows.append([ids[i], ids[j], ids[k_]])
                vals.append([_v(k, unit.kilojoule_per_mole / unit.radian**2),
                             _v(th0, unit.radian)])
            if rows:
                terms.append(_table_term(
                    term_name("angles"), "harmonic_angle_table",
                    [("k", "kJ/mol/rad**2"), ("theta0", "rad")], rows, vals))
        elif isinstance(f, openmm.PeriodicTorsionForce):
            rows, vals = [], []
            for t in range(f.getNumTorsions()):
                i, j, k_, l_, per, ph, k = f.getTorsionParameters(t)
                rows.append([ids[i], ids[j], ids[k_], ids[l_]])
                vals.append([float(per), _v(ph, unit.radian),
                             _v(k, unit.kilojoule_per_mole)])
            if rows:
                terms.append(_table_term(
                    term_name("torsions"), "periodic_torsion_table",
                    [("periodicity", "dimensionless"), ("phase", "rad"),
                     ("k", "kJ/mol")], rows, vals))
        elif isinstance(f, openmm.NonbondedForce):
            if f.getNonbondedMethod() != openmm.NonbondedForce.NoCutoff:
                raise _refuse("NonbondedForce method other than NoCutoff",
                              method=int(f.getNonbondedMethod()))
            if f.getNumParticleParameterOffsets() or \
                    f.getNumExceptionParameterOffsets() or \
                    f.getNumGlobalParameters():
                raise _refuse("NonbondedForce parameter offsets / global "
                              "parameters")
            sigmas, epsilons = np.zeros(n), np.zeros(n)
            for i in range(n):
                q, s, e = f.getParticleParameters(i)
                charges[i] = _v(q, unit.elementary_charge)
                sigmas[i] = _v(s, unit.nanometer)
                epsilons[i] = _v(e, unit.kilojoule_per_mole)
            rows, vals = [], []
            for x in range(f.getNumExceptions()):
                i, j, qp, s, e = f.getExceptionParameters(x)
                rows.append([ids[i], ids[j]])
                vals.append([_v(qp, unit.elementary_charge**2),
                             _v(s, unit.nanometer),
                             _v(e, unit.kilojoule_per_mole)])
            parameters.append({"name": "coulomb_constant",
                               "value": [openmm_coulomb_constant(),
                                         "kJ*nm/mol/e**2"]})
            term = _table_term(
                term_name("nonbonded"), "nonbonded_lb_nocutoff",
                [("charge_product", "e**2"), ("sigma", "nm"),
                 ("epsilon", "kJ/mol")], rows, vals,
                selection="all_pairs")
            term["parameter_refs"] = ["coulomb_constant"]
            terms.append(term)

    particles = []
    atoms = list(topology.atoms())
    for i in range(n):
        el = atoms[i].element
        p = {"id": ids[i], "species": el.symbol if el is not None else "X",
             "mass": [_v(system.getParticleMass(i), unit.dalton), "u"],
             "charge": [float(charges[i]), "e"]}
        if sigmas is not None:
            p["lj_sigma"] = [float(sigmas[i]), "nm"]
            p["lj_epsilon"] = [float(epsilons[i]), "kJ/mol"]
        particles.append(p)

    doc = {"schema_version": "0.2",
           "name": name,
           "particles": particles,
           "parameters": parameters,
           "boundary": {"type": "vacuum"},
           "energy_terms": terms}
    report = {"n_particles": n,
              "forces": kinds,
              "ignored_forces": [k for k in kinds if k in IGNORED_FORCES],
              "n_constraints": system.getNumConstraints(),
              "coulomb_constant": openmm_coulomb_constant(),
              "openmm_version": openmm.__version__}
    return doc, positions, report


def _table_term(name, operator, columns, rows, vals,
                selection="table_entries") -> dict:
    return {"name": name, "operator": operator,
            "selection": {"kind": selection},
            "parameter_refs": [],
            "table": {"columns": [list(c) for c in columns],
                      "atoms": rows, "values": vals}}


def _zero_nonbonded(f) -> bool:
    """A NonbondedForce that contributes exactly zero energy."""
    if not isinstance(f, openmm.NonbondedForce):
        return False
    if f.getNumParticleParameterOffsets() or \
            f.getNumExceptionParameterOffsets() or f.getNumGlobalParameters():
        return False
    for i in range(f.getNumParticles()):
        q, _, e = f.getParticleParameters(i)
        if _v(q, unit.elementary_charge) != 0.0 or \
                _v(e, unit.kilojoule_per_mole) != 0.0:
            return False
    for x in range(f.getNumExceptions()):
        _, _, qp, _, e = f.getExceptionParameters(x)
        if _v(qp, unit.elementary_charge**2) != 0.0 or \
                _v(e, unit.kilojoule_per_mole) != 0.0:
            return False
    return True


def _from_openmm_periodic(system, topology, positions, name):
    """Periodic import without energy terms (ADR-008); see from_openmm."""
    n = system.getNumParticles()
    vsites = [i for i in range(n) if system.isVirtualSite(i)]
    if vsites:
        raise _refuse(f"{len(vsites)} virtual sites", first=vsites[0])
    forces = [system.getForce(k) for k in range(system.getNumForces())]
    kinds = [type(f).__name__ for f in forces]
    energetic = sorted({type(f).__name__ for f in forces
                        if type(f).__name__ not in IGNORED_FORCES
                        and not _zero_nonbonded(f)})
    if energetic:
        raise _refuse(f"periodic systems are imported only without energy "
                      f"terms (ADR-008); this one has {energetic}",
                      forces=energetic)
    a, b, c = [[_v(x, unit.nanometer) for x in vec]
               for vec in system.getDefaultPeriodicBoxVectors()]
    if a[1] or a[2] or b[0] or b[2] or c[0] or c[1]:
        raise _refuse("periodic import supports orthorhombic boxes only",
                      box=[a, b, c])
    atoms = list(topology.atoms())
    particles = []
    for i in range(n):
        el = atoms[i].element
        particles.append({"id": f"a{i:05d}",
                          "species": el.symbol if el is not None else "X",
                          "mass": [_v(system.getParticleMass(i), unit.dalton),
                                   "u"],
                          "charge": [0.0, "e"]})
    doc = {"schema_version": "0.2",
           "name": name,
           "particles": particles,
           "parameters": [],
           "boundary": {"type": "periodic",
                        "box_lengths": [[a[0], "nm"], [b[1], "nm"],
                                        [c[2], "nm"]]},
           "semantics": {"periodicity": "orthorhombic_min_image"},
           "energy_terms": []}
    report = {"n_particles": n,
              "forces": kinds,
              "ignored_forces": [k for k, f in zip(kinds, forces)
                                 if k in IGNORED_FORCES or _zero_nonbonded(f)],
              "n_constraints": system.getNumConstraints(),
              "openmm_version": openmm.__version__}
    return doc, positions, report
