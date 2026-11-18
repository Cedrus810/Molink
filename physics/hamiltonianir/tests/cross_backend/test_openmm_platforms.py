"""OpenMM parity across platforms (infrastructure batch).

Closes the HANDOFF §2 gap: platform probes (CPU vs Reference) were only
done manually during ADR-002; the full parity matrix now runs on every
platform OpenMM offers, so platform-specific expression compilation
cannot drift silently. Tiny systems keep Reference affordable.

Three things are kept apart (acceptance A9): a platform being registered
(plugin present), its declared precision policy, and numeric parity.
- float64 platforms (Reference, CPU) are compared under the float64
  contract, tolerance_policies/m1_parity_v1.json (1e-10).
- mixed platforms (CUDA, OpenCL: fp32 compute, fp64 only at the final
  step) are compared under tolerance_policies/m1_parity_mixed_v1.json,
  never under the float64 contract.
- any other registered platform must be REFUSED with HI-CAP-003.
Only the Context-creation probe may skip (with the OpenMM error as
reason); the parity run itself is never wrapped, so numeric errors always
fail. HAMIR_REQUIRE_PLATFORMS (comma-separated) turns that skip into a
failure, e.g. HAMIR_REQUIRE_PLATFORMS=CUDA on a GPU acceptance machine.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

openmm = pytest.importorskip("openmm")

PLATFORMS = [openmm.Platform.getPlatform(i).getName()
             for i in range(openmm.Platform.getNumPlatforms())]
REQUIRED_PLATFORMS = {p.strip() for p in
                      os.environ.get("HAMIR_REQUIRE_PLATFORMS", "").split(",")
                      if p.strip()}

from tests.cross_backend.test_openmm_parity import (  # noqa: E402
    parity_cases,
)

_POLICIES = Path(__file__).resolve().parents[2] / "tolerance_policies"


def _thresholds(policy: str) -> tuple[float, float]:
    """(energy, force) thresholds of the policy matching the declared
    precision."""
    if policy == "float64":
        p = json.loads((_POLICIES / "m1_parity_v1.json").read_text())
        return p["threshold"], p["threshold"]
    p = json.loads((_POLICIES / "m1_parity_mixed_v1.json").read_text())
    return p["energy_threshold"], p["force_threshold"]


def _platform_usable(platform_name: str) -> tuple[bool, str]:
    """Can a Context be created on this platform here?"""
    system = openmm.System()
    system.addParticle(1.0)
    integrator = openmm.VerletIntegrator(0.001)
    try:
        context = openmm.Context(
            system, integrator, openmm.Platform.getPlatformByName(
                platform_name))
    except openmm.OpenMMException as exc:
        return False, str(exc)
    del context
    return True, ""


@pytest.mark.parametrize("platform_name", PLATFORMS)
def test_parity_on_platform(platform_name):
    from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
    from hamiltonianir.backends.openmm import OpenMMBackend
    from hamiltonianir.backends.openmm.adapter import (
        FLOAT64_PLATFORMS,
        MIXED_PLATFORMS,
    )
    from hamiltonianir.errors import UnsupportedFeatureError
    from hamiltonianir.hir import PhysicalSystem

    if platform_name not in FLOAT64_PLATFORMS | MIXED_PLATFORMS:
        _, doc, _, _ = next(iter(parity_cases()))
        with pytest.raises(UnsupportedFeatureError) as info:
            OpenMMBackend(PhysicalSystem.from_doc(doc),
                          platform_name=platform_name)
        assert info.value.code == "HI-CAP-003"
        return

    usable, why = _platform_usable(platform_name)
    if not usable:
        if platform_name in REQUIRED_PLATFORMS:
            pytest.fail(f"required platform {platform_name} not usable: "
                        f"{why}")
        pytest.skip(f"{platform_name} registered but not usable here: "
                    f"{why}")

    worst_e = worst_f = 0.0
    policy = None
    for name, doc, pos, lam in parity_cases():
        system = PhysicalSystem.from_doc(doc)
        ref = NumPyReferenceInterpreter(system).evaluate(pos, lam)
        backend = OpenMMBackend(system, platform_name=platform_name)
        policy = backend.precision_policy
        out = backend.evaluate(pos, lam)
        for r, o in zip(ref.terms, out.terms):
            worst_e = max(worst_e, abs(r.energy - o.energy)
                          / max(abs(r.energy), 1.0))
            worst_f = max(worst_f,
                          float(np_max_abs(r.forces - o.forces))
                          / max(float(np_max_abs(r.forces)), 1.0))
    e_thr, f_thr = _thresholds(policy)
    assert worst_e < e_thr, (platform_name, policy, worst_e)
    assert worst_f < f_thr, (platform_name, policy, worst_f)


def np_max_abs(a):
    import numpy as np
    return np.max(np.abs(a))
