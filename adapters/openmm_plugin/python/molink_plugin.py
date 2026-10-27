"""Python-side loader for the MOLINK OpenMM plugin (SKELETON).

Once `libmolinkplugin.so` is built and installed into $OPENMM_DIR/lib/plugins,
`loadMOLINKPlugin()` makes the custom Force classes visible to OpenMM's
python layer. TODO(Phase 1): OpenMM needs the class registered with its SWIG
wrapping for direct Python use; until then, plugin forces are created from
C++ or via an XML serialization path if we register one.
"""

from __future__ import annotations

import ctypes
import os

_LOADED = False


def loadMOLINKPlugin(library_path: str | None = None) -> bool:
    """Load libmolinkplugin; returns True on success. Idempotent."""
    global _LOADED
    if _LOADED:
        return True
    candidates = []
    if library_path:
        candidates.append(library_path)
    openmm_dir = os.environ.get("OPENMM_DIR")
    if openmm_dir:
        candidates.append(os.path.join(openmm_dir, "lib", "plugins", "libmolinkplugin.so"))
    candidates.append("libmolinkplugin.so")
    for path in candidates:
        try:
            ctypes.CDLL(path)
            _LOADED = True
            return True
        except OSError:
            continue
    raise OSError(
        "libmolinkplugin.so not found; build adapters/openmm_plugin "
        "on an OpenMM machine first (SKELETON — not yet functional)"
    )
