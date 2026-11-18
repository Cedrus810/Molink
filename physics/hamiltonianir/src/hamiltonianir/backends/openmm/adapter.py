"""OpenMM backend (M1): explicit pairwise adapter.

ADR-002 (final form, after platform probing on OpenMM 8.5.2):
- NonbondedForce/CustomNonbondedForce with NoCutoff do NOT apply minimum
  imaging under PBC (pairs evaluated at raw displacement distance);
- distance()/periodicdistance() are NOT available in CustomNonbondedForce
  expressions on CPU/Reference platforms;
- CustomBondForce + setUsesPeriodicBoundaryConditions(True) DOES apply
  per-pair minimum image (probed exact on a cross-boundary pair).

Therefore every energy term maps to a CustomBondForce that explicitly
enumerates the term's SELECTED pairs — each pair exactly once, minimum
image under PBC, raw distance in vacuum. This mirrors the NumPy kernels
pair-for-pair:

  harmonic_bond  -> "k*(r-r0)^2"          per-bond (k, r0)
  lennard_jones  -> "4*eps*((sig/r)^12 - (sig/r)^6)"  per-bond (eps, sig)
  coulomb_direct -> "k_e*q1*q2/r"         per-bond (q1, q2)

Each term is its own force/system, so per-term energies and forces are
directly comparable to the reference. Lambda terms evaluate their two
endpoint systems and are mixed at the driver level
(U(lambda) = (1-t) U_A + t U_B).

Scale note: one bond per selected pair — exact for M0 system sizes;
neighbor-list strategies are an M5 concern.
"""

from __future__ import annotations

import numpy as np

from hamiltonianir.backends.numpy_ref.report import EnergyReport, TermResult
from hamiltonianir.errors import (
    EvaluationError,
    SemanticsError,
    UnsupportedFeatureError,
)
from hamiltonianir.hir.core import PhysicalSystem
from hamiltonianir.operators import get_operator
from hamiltonianir.operators.coulomb import COULOMB_K_KJNM_PER_MOL_E2

try:
    import openmm
    import openmm.unit as unit
except ImportError as _exc:  # pragma: no cover - env-dependent
    raise ImportError("OpenMM backend requires the openmm package") from _exc

__all__ = ["OpenMMBackend", "check_capability"]

# ADR-005 table operators map onto OpenMM's native forces (vacuum only)
TABLE_OPERATORS = frozenset({"harmonic_bond_table", "harmonic_angle_table",
                             "periodic_torsion_table",
                             "nonbonded_lb_nocutoff"})

SUPPORTED_OPERATORS = TABLE_OPERATORS | frozenset({"harmonic_bond", "lennard_jones",
                                 "coulomb_direct"})

# Declared precision per platform (semantics.md §2a). Reference/CPU
# evaluate the CustomBondForce adapter in float64 end to end and are
# compared under the float64 contract (m1_parity_v1). CUDA/OpenCL compute
# forces in fp32 and only reach fp64 at the final step (OpenMM "mixed";
# measured 2026-11-02 on RTX 2080 Ti: even Precision=double left ~1e-7),
# so they run with Precision=mixed under the declared "mixed" policy and
# are compared with m1_parity_mixed_v1 — never under the float64 contract.
# Any other platform (e.g. HIP) is refused until measured.
# Exception (ADR-005, measured 2026-11-16 on S4): the CPU platform's NATIVE
# NonbondedForce is not float64 (rel. energy 5.6e-7, force 1.9e-5 vs the
# reference), so a CPU backend that contains nonbonded_lb_nocutoff declares
# "mixed"; its native bonded forces stay at float64 level (~1e-15).
FLOAT64_PLATFORMS = frozenset({"Reference", "CPU"})
MIXED_ON_CPU_OPERATORS = frozenset({"nonbonded_lb_nocutoff"})
MIXED_PLATFORMS = frozenset({"CUDA", "OpenCL"})

_EXPRESSIONS = {
    "harmonic_bond": "k*(r-r0)^2",
    "lennard_jones": "4*eps*((sig/r)^12 - (sig/r)^6)",
    "coulomb_direct": "k_e*q1*q2/r",
}


def check_capability(system: PhysicalSystem) -> None:
    """Reject anything this backend cannot map EXACTLY (never approximate
    silently). Raises UnsupportedFeatureError with HI-CAP-003."""
    problems = []
    sem = system.semantics
    if sem.electrostatics != "direct_no_cutoff":
        problems.append(f"electrostatics={sem.electrostatics!r}")
    if sem.cutoff_policy != "none":
        problems.append(f"cutoff_policy={sem.cutoff_policy!r}")
    if sem.periodicity not in ("vacuum", "orthorhombic_min_image"):
        problems.append(f"periodicity={sem.periodicity!r}")
    if system.boundary.mode == "periodic" and system.boundary.box_nm is None:
        problems.append("periodic boundary without box")
    for term in system.terms:
        if term.operator not in SUPPORTED_OPERATORS:
            problems.append(f"term {term.name!r}: operator "
                            f"{term.operator!r} not supported")
        elif term.selection.kind not in get_operator(
                term.operator).allowed_selections:
            problems.append(f"term {term.name!r}: selection kind "
                            f"{term.selection.kind!r} not supported")
    if problems:
        raise UnsupportedFeatureError(
            "OpenMM backend capability mismatch: " + "; ".join(problems),
            code="HI-CAP-003", context={"problems": problems})


class _Entry:
    __slots__ = ("term_name", "operator", "context", "kind", "lambda_name")

    def __init__(self, term_name, operator, context, kind, lambda_name):
        self.term_name = term_name
        self.operator = operator
        self.context = context
        self.kind = kind  # "plain" | "lambda_a" | "lambda_b"
        self.lambda_name = lambda_name


class OpenMMBackend:
    backend_name = "openmm"

    def __init__(self, system: PhysicalSystem, platform_name: str = "CPU"):
        check_capability(system)
        if platform_name == "CPU" and any(
                t.operator in MIXED_ON_CPU_OPERATORS for t in system.terms):
            self.precision_policy = "mixed"
        elif platform_name in FLOAT64_PLATFORMS:
            self.precision_policy = "float64"
        elif platform_name in MIXED_PLATFORMS:
            self.precision_policy = "mixed"
        else:
            raise UnsupportedFeatureError(
                f"OpenMM platform {platform_name!r} has no declared "
                f"precision policy; known: float64 "
                f"{sorted(FLOAT64_PLATFORMS)}, mixed "
                f"{sorted(MIXED_PLATFORMS)}",
                code="HI-CAP-003", context={"platform": platform_name})
        self.system = system
        self._charges = np.asarray(system.particles.charges_e,
                                   dtype=np.float64)
        self._lambda_params = dict(system.lambda_parameters)
        periodic = system.boundary.mode == "periodic"
        box = system.boundary.box_nm if periodic else None

        self.platform = openmm.Platform.getPlatformByName(platform_name)
        self._entries: list[_Entry] = []
        for term in system.terms:
            op = get_operator(term.operator)
            bound = op.bind_term(term, system)
            if bound.indices is not None:  # ADR-005 table operator
                force = self._build_table_force(bound)
                self._entries.append(_Entry(
                    term.name, term.operator, self._context_for(force, box),
                    "plain", None))
                continue
            lambda_name = bound.lambda_name
            variants = ([("plain", bound.params)] if lambda_name is None
                        else [("lambda_a", bound.params_a),
                              ("lambda_b", bound.params_b)])
            for kind, params in variants:
                force = self._build_force(term.operator, bound.pairs, params)
                force.setUsesPeriodicBoundaryConditions(periodic)
                self._entries.append(_Entry(
                    term.name, term.operator, self._context_for(force, box),
                    kind, lambda_name))

    # --- construction helpers -------------------------------------------

    def _build_table_force(self, bound):
        """Native OpenMM force for an ADR-005 table term. The expressions
        are OpenMM's own, so parameters pass through unchanged."""
        idx, tab = bound.indices, bound.table
        if bound.operator == "harmonic_bond_table":
            force = openmm.HarmonicBondForce()
            for (i, j), k, r0 in zip(idx, tab["k"], tab["r0"]):
                force.addBond(int(i), int(j), float(r0), float(k))
        elif bound.operator == "harmonic_angle_table":
            force = openmm.HarmonicAngleForce()
            for (i, j, k_), k, t0 in zip(idx, tab["k"], tab["theta0"]):
                force.addAngle(int(i), int(j), int(k_), float(t0), float(k))
        elif bound.operator == "periodic_torsion_table":
            force = openmm.PeriodicTorsionForce()
            for (i, j, k_, l_), n, ph, k in zip(
                    idx, tab["periodicity"], tab["phase"], tab["k"]):
                force.addTorsion(int(i), int(j), int(k_), int(l_),
                                 int(round(n)), float(ph), float(k))
        elif bound.operator == "nonbonded_lb_nocutoff":
            from hamiltonianir.importers.openmm_system import (
                openmm_coulomb_constant,
            )
            declared = bound.params["coulomb_constant"]
            native = openmm_coulomb_constant()
            if declared != native:
                raise UnsupportedFeatureError(
                    f"term {bound.term_name!r}: declared Coulomb constant "
                    f"{declared!r} differs from this OpenMM build's "
                    f"{native!r}; NonbondedForce cannot represent it",
                    code="HI-CAP-003",
                    context={"declared": declared, "native": native})
            force = openmm.NonbondedForce()
            force.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
            for q, s, e in zip(self._charges, bound.particle_sigma,
                               bound.particle_epsilon):
                force.addParticle(float(q), float(s), float(e))
            for (i, j), qq, s, e in zip(idx, tab["charge_product"],
                                        tab["sigma"], tab["epsilon"]):
                force.addException(int(i), int(j), float(qq), float(s),
                                   float(e))
        else:  # pragma: no cover - guarded by check_capability
            raise AssertionError(bound.operator)
        return force

    def _context_for(self, force, box):
        system = openmm.System()
        for m_u in self.system.particles.masses_u:
            system.addParticle(float(m_u))
        if box is not None:
            system.setDefaultPeriodicBoxVectors(
                openmm.Vec3(box[0], 0, 0), openmm.Vec3(0, box[1], 0),
                openmm.Vec3(0, 0, box[2]))
        system.addForce(force)
        # only GPU platforms expose the Precision property
        properties = ({"Precision": "mixed"}
                      if self.platform.getName() in MIXED_PLATFORMS else {})
        return openmm.Context(system, openmm.VerletIntegrator(0.001),
                              self.platform, properties)

    def _build_force(self, operator, pairs, params):
        force = openmm.CustomBondForce(_EXPRESSIONS[operator])
        if operator == "harmonic_bond":
            force.addPerBondParameter("k")
            force.addPerBondParameter("r0")
            for i, j in pairs:
                force.addBond(int(i), int(j),
                              (float(params["k"]), float(params["r0"])))
        elif operator == "lennard_jones":
            force.addPerBondParameter("eps")
            force.addPerBondParameter("sig")
            for i, j in pairs:
                force.addBond(int(i), int(j),
                              (float(params["epsilon"]),
                               float(params["sigma"])))
        elif operator == "coulomb_direct":
            force.addGlobalParameter("k_e", COULOMB_K_KJNM_PER_MOL_E2)
            force.addPerBondParameter("q1")
            force.addPerBondParameter("q2")
            for i, j in pairs:
                force.addBond(int(i), int(j),
                              (float(self._charges[i]),
                               float(self._charges[j])))
        else:
            raise AssertionError(f"unreachable operator {operator!r}")
        return force

    # --- evaluation -------------------------------------------------------

    def evaluate(self, positions, lambdas: dict[str, float] | None = None
                 ) -> EnergyReport:
        positions = np.asarray(positions, dtype=np.float64)
        n = len(self.system.particles)
        if positions.shape != (n, 3) or not np.all(np.isfinite(positions)):
            raise EvaluationError(
                f"positions must be finite with shape ({n}, 3)",
                code="HI-EVL-001")
        lambdas = dict(lambdas) if lambdas else {}
        pos_quantity = unit.Quantity(positions, unit.nanometer)

        per_term: dict[str, dict[str, tuple[float, np.ndarray]]] = {}
        for entry in self._entries:
            entry.context.setPositions(pos_quantity)
            state = entry.context.getState(getEnergy=True, getForces=True)
            energy = state.getPotentialEnergy().value_in_unit(
                unit.kilojoule_per_mole)
            forces = state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer)
            per_term.setdefault(entry.term_name, {})[entry.kind] = (
                float(energy), np.asarray(forces, dtype=np.float64))

        results: list[TermResult] = []
        total_energy = 0.0
        total_forces = np.zeros_like(positions)
        for term in self.system.terms:  # declaration order (same as ref)
            variants = per_term[term.name]
            if "plain" in variants:
                energy, forces = variants["plain"]
                results.append(TermResult(term.name, term.operator, energy,
                                          forces))
            else:
                name = next(e.lambda_name for e in self._entries
                            if e.term_name == term.name)
                lp = self._lambda_params[name]
                if name not in lambdas:
                    raise SemanticsError(
                        f"lambda {name!r} has no value", code="HI-SEM-003")
                t = float(lambdas[name])
                if not lp.contains(t):
                    raise SemanticsError(
                        f"lambda {name!r} = {t} outside [{lp.lower}, "
                        f"{lp.upper}]", code="HI-SEM-003")
                ua, fa = variants["lambda_a"]
                ub, fb = variants["lambda_b"]
                energy = (1.0 - t) * ua + t * ub
                forces = (1.0 - t) * fa + t * fb
                results.append(TermResult(term.name, term.operator, energy,
                                          forces, lambda_name=name,
                                          dudlambda=ub - ua))
            total_energy = total_energy + results[-1].energy
            total_forces = total_forces + results[-1].forces
        return EnergyReport(terms=tuple(results), total_energy=total_energy,
                            forces=total_forces, lambdas=lambdas)
