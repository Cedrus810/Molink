"""Retired loader for the historical MOLINKForce skeleton.

The active C++ implementation lives in projects/openmm-kokkos. It does not
yet expose a Python Force wrapper. See adapters/openmm_plugin/README.md.
"""

from __future__ import annotations

def loadMOLINKPlugin(library_path: str | None = None) -> bool:
    """Reject the incompatible old plugin instead of reporting a usable Force."""
    raise RuntimeError(
        "The adapters/openmm_plugin skeleton is retired; use the C++ plugin in "
        "projects/openmm-kokkos. Its Python Force wrapper is not implemented. "
        "See adapters/openmm_plugin/README.md."
    )
