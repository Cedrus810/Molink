"""Static check for a module that replaces an existing energy term (2026-12-22; MOLINK molink.system_patch replace_force).

Swapping a force out is only physical when the module that comes in says that it stands for exactly that term. Two
statements count, and every one that is present must agree:
- the module manifest: physics.displaces lists the force class it replaces (e.g. NonbondedForce);
- the admission declaration (ADR-008), when the module is admitted: displaces_terms is not empty (empty = added on top).
No module code runs here.
"""
from __future__ import annotations

from hamiltonianir.plugins.static_checks import AdmissionFinding

CHECK = "replacement"


def check_replacement(target: str, manifest: dict, declaration=None) -> list[AdmissionFinding]:
    """Findings with status "fail"; empty when the module may replace `target` (an OpenMM force class name)."""
    name = manifest.get("name")
    out = []
    listed = (manifest.get("physics") or {}).get("displaces") or []
    if not isinstance(listed, (list, tuple)) or target not in listed:
        out.append(AdmissionFinding("static", CHECK, "fail", "HI-PLG-003",
                                    f"module {name!r} does not declare that it replaces {target} (manifest physics.displaces is "
                                    f"{list(listed) if isinstance(listed, (list, tuple)) else listed!r}); without it the "
                                    f"{target} energy would be lost", {"target": target, "displaces": listed}))
    if declaration is not None and not declaration.displaces_terms:
        out.append(AdmissionFinding("static", CHECK, "fail", "HI-PLG-003",
                                    f"module {name!r} was admitted as an added term (displaces_terms is empty), not as a "
                                    f"replacement of {target}", {"target": target}))
    return out
