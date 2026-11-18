"""NumPy reference interpreter (#005).

Slow, structured, auditable: terms are evaluated in declaration order,
lambda terms as linear endpoint mixtures, energies accumulated in a fixed
order so decomposition is bit-reproducible.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from hamiltonianir.backends.numpy_ref.kernels import evaluate_bound_term
from hamiltonianir.backends.numpy_ref.report import EnergyReport, TermResult
from hamiltonianir.errors import EvaluationError, SemanticsError
from hamiltonianir.hir.core import PhysicalSystem
from hamiltonianir.operators import get_operator

__all__ = ["NumPyReferenceInterpreter"]


class NumPyReferenceInterpreter:
    backend_name = "numpy_ref"

    def __init__(self, system: PhysicalSystem):
        self.system = system
        self._terms = [get_operator(t.operator).bind_term(t, system)
                       for t in system.terms]
        self._charges = np.asarray(system.particles.charges_e,
                                   dtype=np.float64)
        self._box = (np.asarray(system.boundary.box_nm, dtype=np.float64)
                     if system.boundary.mode == "periodic" else None)

    def _validate_positions(self, positions: np.ndarray) -> np.ndarray:
        positions = np.asarray(positions, dtype=np.float64)
        n = len(self.system.particles)
        if positions.shape != (n, 3):
            raise EvaluationError(
                f"positions must have shape ({n}, 3), got {positions.shape}",
                code="HI-EVL-001")
        if not np.all(np.isfinite(positions)):
            raise EvaluationError("positions contain non-finite values",
                                  code="HI-EVL-001")
        return positions

    def _lambda_value(self, name: str, lambdas: dict[str, float]) -> float:
        if name not in self.system.lambda_parameters:
            raise SemanticsError(
                f"lambda parameter {name!r} is not declared",
                code="HI-SEM-001")
        if name not in lambdas:
            raise SemanticsError(
                f"lambda parameter {name!r} has no value; provide "
                "lambdas={...}",
                code="HI-SEM-003")
        value = float(lambdas[name])
        lp = self.system.lambda_parameters[name]
        if not lp.contains(value):
            raise SemanticsError(
                f"lambda {name!r} = {value} outside [{lp.lower}, {lp.upper}]",
                code="HI-SEM-003")
        return value

    def evaluate(self, positions, lambdas: dict[str, float] | None = None
                 ) -> EnergyReport:
        positions = self._validate_positions(positions)
        lambdas = dict(lambdas) if lambdas else {}
        unknown = set(lambdas) - set(self.system.lambda_parameters)
        if unknown:
            raise SemanticsError(
                f"unknown lambda parameter(s): {sorted(unknown)}",
                code="HI-SEM-001")

        results: list[TermResult] = []
        total_forces = np.zeros_like(positions)
        total_energy = 0.0
        for bound in self._terms:  # declaration order (fixed accumulation)
            if bound.lambda_name is None:
                energy, forces = evaluate_bound_term(
                    bound, positions, self._box, self._charges)
                results.append(TermResult(bound.term_name, bound.operator,
                                          energy, forces))
            else:
                t = self._lambda_value(bound.lambda_name, lambdas)
                ua, fa = evaluate_bound_term(
                    replace(bound, params=bound.params_a), positions,
                    self._box, self._charges)
                ub, fb = evaluate_bound_term(
                    replace(bound, params=bound.params_b), positions,
                    self._box, self._charges)
                energy = (1.0 - t) * ua + t * ub
                forces = (1.0 - t) * fa + t * fb
                results.append(TermResult(
                    bound.term_name, bound.operator, energy, forces,
                    lambda_name=bound.lambda_name, dudlambda=ub - ua))
            with np.errstate(over="ignore", invalid="ignore"):
                total_energy = total_energy + results[-1].energy
                total_forces = total_forces + results[-1].forces

        # finite terms can still overflow when mixed or accumulated
        if not (np.isfinite(total_energy)
                and np.all(np.isfinite(total_forces))):
            raise EvaluationError(
                "non-finite total energy/forces after accumulation "
                "(overflow; see docs/semantics.md singularity policy)",
                code="HI-EVL-002")
        return EnergyReport(terms=tuple(results), total_energy=total_energy,
                            forces=total_forces, lambdas=lambdas)
