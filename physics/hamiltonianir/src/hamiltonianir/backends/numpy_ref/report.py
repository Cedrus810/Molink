"""Evaluation result records (#005)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TermResult:
    name: str
    operator: str
    energy: float                 # kJ/mol
    forces: np.ndarray            # (N, 3) contribution, kJ/mol/nm
    lambda_name: str | None = None
    dudlambda: float | None = None  # dU/dlambda (kJ/mol), constant in q for M0


@dataclass(frozen=True)
class EnergyReport:
    terms: tuple[TermResult, ...]
    total_energy: float
    forces: np.ndarray            # (N, 3) total forces
    lambdas: dict[str, float]

    def term(self, name: str) -> TermResult:
        for t in self.terms:
            if t.name == name:
                return t
        raise KeyError(name)

    def to_json_dict(self) -> dict:
        return {
            "total_energy": self.total_energy,
            "lambdas": dict(self.lambdas),
            "forces": self.forces.tolist(),
            "terms": [
                {
                    "name": t.name,
                    "operator": t.operator,
                    "energy": t.energy,
                    "lambda_name": t.lambda_name,
                    "dudlambda": t.dudlambda,
                    "forces": t.forces.tolist(),
                }
                for t in self.terms
            ],
        }
