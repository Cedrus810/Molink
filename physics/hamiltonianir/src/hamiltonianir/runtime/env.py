"""Environment fingerprint (#009 support, used by reports).

Deterministic: no timestamps, no paths — only interpreter identity and
package versions. Same environment -> same environment_id.
"""

from __future__ import annotations

import hashlib
import platform
from importlib import metadata

_TRACKED_PACKAGES = (
    "numpy", "scipy", "pydantic", "pyyaml", "pint", "click",
    "pytest", "hypothesis", "openmm", "jax",
)


def environment_fingerprint() -> dict:
    packages = {}
    for name in _TRACKED_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "machine": platform.machine(),
        "packages": packages,
    }


def environment_id() -> str:
    from hamiltonianir.serialization.hashing import canonical_json
    return hashlib.sha256(
        canonical_json(environment_fingerprint()).encode("utf-8")
    ).hexdigest()
