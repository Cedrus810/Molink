"""Validation rule protocol (#008).

Rules declare applicability explicitly: a non-applicable rule reports
`not_applicable` with a reason instead of silently vanishing. Outcomes are
plain data; report assembly lives in validation/report.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.hir.core import PhysicalSystem


@dataclass(frozen=True)
class CheckContext:
    system: PhysicalSystem
    positions: np.ndarray
    lambdas: dict[str, float] = field(default_factory=dict)
    # set by the runner after successful binding; rules that need it
    # declare needs_interpreter = True
    interpreter: NumPyReferenceInterpreter | None = None


@dataclass(frozen=True)
class CheckOutcome:
    rule: str
    applicable: bool
    status: str  # "pass" | "fail" | "not_applicable"
    metrics: dict[str, Any] = field(default_factory=dict)
    tolerance_policy_id: str | None = None
    message: str = ""

    def to_json_dict(self) -> dict:
        return {
            "rule": self.rule,
            "applicable": self.applicable,
            "status": self.status,
            "metrics": _json_safe(self.metrics),
            "tolerance_policy_id": self.tolerance_policy_id,
            "message": self.message,
        }


def _json_safe(value: Any) -> Any:
    """Strict-JSON view of metrics: non-finite floats become the strings
    "nan" / "inf" / "-inf" (json.dumps would otherwise emit non-standard
    NaN/Infinity tokens, and a NaN residual must stay visible)."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return repr(float(value))
    return value


class ValidationRule:
    id: str = ""
    needs_interpreter: bool = False

    def applicable(self, ctx: CheckContext) -> bool:
        return True

    def inapplicable_reason(self, ctx: CheckContext) -> str:
        return "not applicable"

    def check(self, ctx: CheckContext) -> CheckOutcome:
        raise NotImplementedError
