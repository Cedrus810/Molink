"""Optimization pass framework (M3, research plan WP3).

Every pass runs ONLY when its declared preconditions hold, and produces
the full provenance block the plan requires:

  pass_id / version, preconditions, before_ir_hash, after_ir_hash,
  semantic_equivalence (level + justification), numerical risk notes,
  validation_suite_ids, reversible (fallback) flag.

A pass that cannot justify its preconditions REFUSES (returns refused=...),
never approximates silently. Refusals and applications are both recorded —
the plan's acceptance test is that deliberately illegal transformations
are refused with traceable reasons.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.backends.numpy_ref.report import EnergyReport
from hamiltonianir.errors import HIRError
from hamiltonianir.hir.core import PhysicalSystem
from hamiltonianir.serialization.hashing import hash_json_dict

# what each pass promises about its output vs input
LEVEL_EXACT = "bitwise_identical"
LEVEL_TOLERANCE = "within_declared_tolerance"

VALIDATION_SUITES = ("tests/unit/test_passes.py",
                     "tests/properties/test_force_gradient.py")


@dataclass(frozen=True)
class PassPrecondition:
    name: str
    description: str


@dataclass
class PassResult:
    pass_id: str
    pass_version: str
    applied: bool
    refused_reason: str | None = None
    before_hash: str = ""
    after_hash: str = ""
    semantic_equivalence: str = ""
    numerical_notes: str = ""
    validation_suite_ids: tuple[str, ...] = ()
    reversible: bool = True
    details: dict[str, Any] = field(default_factory=dict)

    def provenance(self) -> dict:
        return {
            "pass_id": self.pass_id,
            "pass_version": self.pass_version,
            "applied": self.applied,
            "refused_reason": self.refused_reason,
            "before_ir_hash": self.before_hash,
            "after_ir_hash": self.after_hash,
            "semantic_equivalence": self.semantic_equivalence,
            "numerical_notes": self.numerical_notes,
            "validation_suite_ids": list(self.validation_suite_ids),
            "reversible": self.reversible,
            "details": self.details,
        }


# bump whenever the fingerprint payload changes: old compile-cache /
# autotune keys then stop matching instead of being trusted
FINGERPRINT_VERSION = 3


def system_fingerprint(system: PhysicalSystem) -> str:
    """Identity of the declared physical model, stable across construction
    orders (particles are canonically sorted at HIR build).

    Covers everything a backend may capture into compiled code: the MIR
    (operators, parameters), the concrete pair index lists, per-particle
    charges/masses/species, boundary mode + box, semantics policies and
    lambda bounds. v1 hashed only the MIR export (n_pairs, no charges, no
    box) — two models differing only in charge or box collided. v3 adds
    per-particle LJ parameters; table-operator entries enter through the
    MIR table digests (ADR-005)."""
    from hamiltonianir.mir import build_mir
    mir = build_mir(system)
    payload = {
        "fingerprint_version": FINGERPRINT_VERSION,
        "mir": mir.to_json_dict(),
        "pairs": {k.node_id: [list(p) for p in k.pairs]
                  for k in mir.pair_kernels},
        "particles": {"ids": list(system.particles.ids),
                      "species": list(system.particles.species),
                      "masses_u": list(system.particles.masses_u),
                      "charges_e": list(system.particles.charges_e),
                      "lj_sigma_nm": (list(system.particles.lj_sigma_nm)
                                      if system.particles.lj_sigma_nm
                                      is not None else None),
                      "lj_epsilon_kjmol": (
                          list(system.particles.lj_epsilon_kjmol)
                          if system.particles.lj_epsilon_kjmol is not None
                          else None)},
        "boundary": {"mode": system.boundary.mode,
                     "box_nm": (list(system.boundary.box_nm)
                                if system.boundary.box_nm is not None
                                else None)},
        "semantics": system.semantics.model_dump(mode="json"),
        "lambda_parameters": {n: [lp.lower, lp.upper] for n, lp in
                              sorted(system.lambda_parameters.items())},
    }
    return hash_json_dict(payload)


class OptimizationPass:
    pass_id: str = ""
    pass_version: str = "1.0"
    preconditions: tuple[PassPrecondition, ...] = ()

    def check_preconditions(self, system: PhysicalSystem) -> str | None:
        """Return a refusal reason, or None if all hold."""
        raise NotImplementedError

    def apply(self, system: PhysicalSystem) -> tuple[PhysicalSystem, dict]:
        """Return (new_system, details). Only called when preconditions
        hold. Must NOT change declared physics."""
        raise NotImplementedError

    def run(self, system: PhysicalSystem,
            positions=None, lambdas: dict[str, float] | None = None
            ) -> PassResult:
        before = system_fingerprint(system)
        base = dict(pass_id=self.pass_id, pass_version=self.pass_version,
                    before_hash=before,
                    validation_suite_ids=VALIDATION_SUITES)
        reason = self.check_preconditions(system)
        if reason is not None:
            return PassResult(applied=False, refused_reason=reason, **base)
        new_system, details = self.apply(system)
        after = system_fingerprint(new_system)

        numerical_notes = "no numeric difference expected"
        # what backs the equivalence claim: the pass's structural argument
        # alone, or that plus bitwise equality at finitely many sample
        # points (a witness, not a proof over all q and lambda)
        evidence = {"kind": "structural_argument_only"}
        if positions is not None:
            numerical_notes, points = self._verify_numerics(
                system, new_system, positions, lambdas)
            if numerical_notes.startswith("MISMATCH"):
                return PassResult(applied=False,
                                  refused_reason=numerical_notes, **base)
            evidence = {"kind": "structural_argument_plus_numeric_witness",
                        "lambda_points": points,
                        "n_position_sets": 1}
        return PassResult(applied=True, after_hash=after,
                          semantic_equivalence=LEVEL_EXACT,
                          numerical_notes=numerical_notes, **base,
                          details={**details, "equivalence_evidence":
                                   evidence})

    @staticmethod
    def _lambda_points(system: PhysicalSystem,
                       lambdas: dict[str, float] | None) -> list[dict]:
        """Sample points for the numeric gate: the caller's lambdas plus,
        for every declared lambda, its lower and upper endpoint (others
        held at the caller's value, or at their lower bound if absent)."""
        names = sorted(system.lambda_parameters)
        if not names:
            return [dict(lambdas or {})]
        base = {n: (lambdas or {}).get(n,
                                       system.lambda_parameters[n].lower)
                for n in names}
        points = [base]
        for n in names:
            lp = system.lambda_parameters[n]
            for v in (lp.lower, lp.upper):
                pt = {**base, n: v}
                if pt not in points:
                    points.append(pt)
        return points

    @staticmethod
    def _compare_reports(r_old: EnergyReport, r_new: EnergyReport
                         ) -> str | None:
        """Bitwise comparison of every observable the reference promises:
        total energy, total forces, per-term energy/forces, per-lambda
        dU/dlambda. A term present only in the old report must be an exact
        zero (DeadTermElimination); a term only in the new one is a
        mismatch."""
        import numpy as np
        if r_old.total_energy != r_new.total_energy:
            return (f"total energy {r_old.total_energy} != "
                    f"{r_new.total_energy}")
        if not np.array_equal(r_old.forces, r_new.forces):
            return "total forces differ bitwise"
        new_terms = {t.name: t for t in r_new.terms}
        old_names = {t.name for t in r_old.terms}
        extra = sorted(set(new_terms) - old_names)
        if extra:
            return f"pass introduced terms {extra}"
        for t in r_old.terms:
            u = new_terms.get(t.name)
            if u is None:
                if t.energy != 0.0 or np.any(t.forces != 0.0) or \
                        (t.dudlambda not in (None, 0.0)):
                    return f"removed term {t.name!r} was not identically 0"
                continue
            if t.energy != u.energy:
                return f"term {t.name!r} energy {t.energy} != {u.energy}"
            if not np.array_equal(t.forces, u.forces):
                return f"term {t.name!r} forces differ bitwise"
            if t.lambda_name != u.lambda_name or t.dudlambda != u.dudlambda:
                return (f"term {t.name!r} dU/d{t.lambda_name} "
                        f"{t.dudlambda} != dU/d{u.lambda_name} "
                        f"{u.dudlambda}")
        return None

    def _verify_numerics(self, old: PhysicalSystem, new: PhysicalSystem,
                         positions, lambdas) -> tuple[str, list[dict]]:
        points = self._lambda_points(old, lambdas)
        for pt in points:
            try:
                r_old = NumPyReferenceInterpreter(old).evaluate(positions,
                                                                pt)
                r_new = NumPyReferenceInterpreter(new).evaluate(positions,
                                                                pt)
            except HIRError as exc:
                return (f"MISMATCH at lambdas={pt}: evaluation failed "
                        f"after pass: {exc.code}"), points
            problem = self._compare_reports(r_old, r_new)
            if problem is not None:
                return f"MISMATCH at lambdas={pt}: {problem}", points
        return (f"verified bitwise-identical (energy, forces, per-term, "
                f"dU/dlambda) at the provided positions and "
                f"{len(points)} lambda point(s) incl. endpoints"), points


class PassRegistry:
    def __init__(self):
        self._passes: dict[str, OptimizationPass] = {}

    def register(self, p: OptimizationPass) -> None:
        self._passes[p.pass_id] = p

    def get(self, pass_id: str) -> OptimizationPass:
        return self._passes[pass_id]

    def ids(self) -> list[str]:
        return sorted(self._passes)

    def run_pipeline(self, system: PhysicalSystem, positions=None,
                     lambdas: dict[str, float] | None = None,
                     only: list[str] | None = None) -> list[PassResult]:
        results = []
        for pid in (only or self.ids()):
            results.append(self._passes[pid].run(system, positions, lambdas))
        return results


def default_registry() -> PassRegistry:
    from hamiltonianir.passes.safe import (
        DeadTermEliminationPass,
        ExclusionDedupPass,
        PairOrderCanonicalizationPass,
    )
    reg = PassRegistry()
    for p in (ExclusionDedupPass(), DeadTermEliminationPass(),
              PairOrderCanonicalizationPass()):
        reg.register(p)
    return reg
