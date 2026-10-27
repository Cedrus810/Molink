"""MOLINK: relinkable heterogeneous scheduling runtime for OpenMM.

Research scaffold (v0.1). Python side implements manifest validation, the
Scheduling IR (Task/Edge/Buffer), declarative legality checks, and a
conservative list scheduler. See ARCHITECTURE_DESIGN_v0.1.md for the design
and CONSTRUCTION_PLAN_v0.1.md for the build order.
"""

__version__ = "0.1.0"

from .manifest import Diagnostic, ValidationResult, load_manifest, validate_manifest
from .ir import Buffer, Edge, Graph, Task, Variant, CycleError
from .legality import LegalityReport, check
from .scheduler import ExecutionPlan, make_plan, select_variants

__all__ = [
    "Diagnostic",
    "ValidationResult",
    "load_manifest",
    "validate_manifest",
    "Buffer",
    "Edge",
    "Graph",
    "Task",
    "Variant",
    "CycleError",
    "LegalityReport",
    "check",
    "ExecutionPlan",
    "make_plan",
    "select_variants",
]
