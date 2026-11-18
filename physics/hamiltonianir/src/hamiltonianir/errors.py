"""Deterministic error hierarchy.

Every user-visible failure carries a stable error code documented in
docs/semantics.md. Codes are part of the public contract: never renumber,
only append.
"""

from __future__ import annotations


class HIRError(Exception):
    """Base class for all HamiltonianIR errors with a stable error code."""

    code = "HI-000"

    def __init__(self, message: str, *, code: str | None = None,
                 context: dict | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        self.context = dict(context) if context else {}


class SchemaError(HIRError):
    """Structural schema violations (HI-SCH-*)."""


class UnitError(HIRError):
    """Unit parsing and dimension mismatches (HI-UNT-*)."""


class DanglingReferenceError(HIRError):
    """Unresolvable or duplicated references (HI-REF-*)."""


class SemanticsError(HIRError):
    """Conflicting or invalid semantic declarations (HI-SEM-*)."""


class UnsupportedFeatureError(HIRError):
    """Feature outside the declared capability set (HI-CAP-*)."""


class EvaluationError(HIRError):
    """Runtime evaluation problems (HI-EVL-*)."""


class PluginAdmissionError(HIRError):
    """Plugin admission failures (HI-PLG-*)."""
