"""Evidence report assembly (#008), following docs/semantics.md §6 and the
research plan §5.2 field structure."""

from __future__ import annotations

import numpy as np

import hamiltonianir
from hamiltonianir.hir.schema import PhysicalSystemDoc
from hamiltonianir.runtime.env import environment_fingerprint, environment_id
from hamiltonianir.serialization.hashing import content_hash
from hamiltonianir.validation.base import CheckOutcome

REPORT_SCHEMA_VERSION = "0.1"


def build_report(doc: PhysicalSystemDoc, outcomes: list[CheckOutcome],
                 backend: str = "numpy_ref") -> dict:
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "physical_ir_hash": content_hash(doc),
        "backend": backend,
        "backend_version": (f"hamiltonianir={hamiltonianir.__version__} "
                            f"numpy={np.__version__}"),
        "environment_id": environment_id(),
        "environment": environment_fingerprint(),
        "precision_policy": "float64",
        "checks": [o.to_json_dict() for o in outcomes],
        "status": ("fail" if any(o.status == "fail" for o in outcomes)
                   else "pass"),
    }
