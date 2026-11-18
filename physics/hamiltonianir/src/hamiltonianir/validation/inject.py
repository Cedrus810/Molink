"""Defect injection for validation demos and tests (#008 / batch 6).

Two injectable defect classes in M0:

- "sign_flip:<term>" — negate a term's force contribution (classic sign
  bug). Detected by force_gradient_consistency, localized to the term.
- "unit_dim:<param>=<wrong_unit>" — replace a parameter's declared unit
  with a dimensionally wrong one. Detected by units_consistency with
  HI-UNT-001 at binding.

Known limitation (documented, not hidden): same-dimension magnitude bugs
(e.g. an angstrom NUMBER typed where nm was expected) are NOT detectable
by dimensional analysis; catching those needs physical plausibility
checks, out of M0 scope.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.backends.numpy_ref.report import EnergyReport, TermResult
from hamiltonianir.errors import HIRError, SemanticsError
from hamiltonianir.hir.core import PhysicalSystem


@dataclass(frozen=True)
class SignFlipInterpreter:
    """Wraps the reference interpreter; forces of one term come out
    negated while energies stay untouched — a force-sign bug."""
    inner: NumPyReferenceInterpreter
    flipped_term: str

    @property
    def system(self) -> PhysicalSystem:
        return self.inner.system

    def evaluate(self, positions, lambdas: dict[str, float] | None = None
                 ) -> EnergyReport:
        rep = self.inner.evaluate(positions, lambdas)
        flipped = []
        total_forces = np.zeros_like(rep.forces)
        energy = 0.0
        for t in rep.terms:
            if t.name == self.flipped_term:
                t = TermResult(t.name, t.operator, t.energy, -t.forces,
                               t.lambda_name, t.dudlambda)
            flipped.append(t)
            energy = energy + t.energy
            total_forces = total_forces + t.forces
        return EnergyReport(terms=tuple(flipped), total_energy=energy,
                            forces=total_forces, lambdas=rep.lambdas)


def parse_injection(spec: str):
    """'sign_flip:bonds' -> ('sign_flip', 'bonds')
    'unit_dim:bond_k=kJ/mol' -> ('unit_dim', 'bond_k', 'kJ/mol')"""
    kind, _, rest = spec.partition(":")
    if kind == "sign_flip":
        if not rest:
            raise HIRError("sign_flip needs a term name", code="HI-EVL-001")
        return "sign_flip", rest
    if kind == "unit_dim":
        param, sep, unit = rest.partition("=")
        if not (param and sep and unit):
            raise HIRError(
                "unit_dim needs param=unit", code="HI-EVL-001")
        return "unit_dim", param, unit
    raise HIRError(f"unknown injection {spec!r}", code="HI-EVL-001")


def inject_unit_defect(system: PhysicalSystem, param: str,
                       wrong_unit: str) -> PhysicalSystem:
    """Return a copy of the system where `param` carries a wrong-dimension
    unit; binding (and hence units_consistency) then fails on the term."""
    if param not in system.parameters:
        raise SemanticsError(f"unknown parameter {param!r}",
                             code="HI-REF-001")
    params = dict(system.parameters)
    old = params[param]
    params[param] = type(old)(name=old.name, value=old.value,
                              unit=wrong_unit)
    return type(system)(
        name=system.name, particles=system.particles,
        topology=system.topology, boundary=system.boundary,
        parameters=params, terms=system.terms,
        lambda_parameters=system.lambda_parameters,
        semantics=system.semantics)
