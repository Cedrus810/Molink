"""Task 5 with an independent Cross-PME channel (review 2026-12-15: the earlier exchange checks only used rank-1
electrostatics). ala2, active = TORSION[P,L], LJ_ATTR[P,L], ELEC[P,L] (Cross-PME), 4 states x 4 frames.

Four full energies and Phi are evaluated in the same Context on ``PLATFORM`` (Reference: every term in float64
except the Cross-PME module, which runs on the GPU through MOLINK's host path with float32 positions).
Threshold from the measured noise (POLICY.md "HREX Delta with Cross-PME").
"""

from __future__ import annotations

import numpy as np
import openmm
import openmm.unit as u
import pytest

from hdex.ir.channels import ChannelKey as K
from hdex.ir.channels import ChannelKind as CK
from hdex.ir.decompose import decompose_system
from hdex.ir.groups import GroupMap
from hdex.operators.auxiliary import AuxiliaryState, FeasibleDomain, build_auxiliary_system
from hdex.pme.cross_pme import DEFAULT_LIB
from hdex.replica.exchange import log_acceptance
from hdex.replica.graph import ReplicaGraph
from hdex.replica.runner import KB

try:
    openmm.Platform.getPlatformByName("CUDA")
    import os

    HAVE = os.path.isfile(os.environ.get("HDEX_CROSS_PME_LIB", DEFAULT_LIB))
except Exception:
    HAVE = False
pytestmark = pytest.mark.skipif(not HAVE, reason="needs CUDA and the Cross-PME module")

ACTIVE = [K(CK.TORSION, ("P", "L")), K(CK.LJ_ATTR, ("P", "L")), K(CK.ELEC, ("P", "L"))]
T = 300.0


def cross_aux(ts):
    g = GroupMap.from_selections(ts.topology, residues={"P": [0, 2], "L": [1]}, rest="W")
    d = decompose_system(ts.system, g)
    n = len(ACTIVE)
    return build_auxiliary_system(ts.system, d, ACTIVE, FeasibleDomain(np.full(n, -0.9), np.full(n, 1.0)),
                                  cross_pme=True)


def cross_graph(aux):
    th = [
        np.zeros(3),
        aux.theta_from(values={ACTIVE[2]: -0.3}),
        aux.theta_from(values={ACTIVE[0]: -0.4, ACTIVE[2]: -0.5}),
        aux.theta_from(values={ACTIVE[0]: -0.6, ACTIVE[1]: -0.3, ACTIVE[2]: -0.7}),
    ]
    return ReplicaGraph(tuple(AuxiliaryState(i, t) for i, t in enumerate(th)), ((0, 1), (1, 2), (2, 3)), 1)


def _context(aux, platform, precision, box):
    props = {"Precision": precision} if platform == "CUDA" else {}
    c = openmm.Context(aux.system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName(platform), props)
    c.setPeriodicBoxVectors(*[openmm.Vec3(*r) for r in box])
    return c


# The reference Delta is always the four full energies on the Reference platform (float64 except the module's
# float32 positions). Four *mixed-precision* totals (|U| ~ 2.8e4 kJ/mol) differ from it by up to 1.3e-4 / 7.8e-4
# (experiments/2026-12-15_task5/delta_cuda_noise.log, smoke_cross.log) while the cached Delta on the same mixed
# Context does not, so mixed totals are not used as the reference.
@pytest.mark.parametrize("platform,precision,tol", [
    ("Reference", "", 1e-8),   # measured 2.0e-12
    ("CUDA", "double", 1e-6),  # measured 4.2e-8 vs Reference (2.8e-11 within one CUDA double Context)
    ("CUDA", "mixed", 1e-3),   # measured 4.1e-6 here, <= 8e-6 on equilibrated coordinates (delta_cuda_noise.log)
], ids=["reference", "cuda_double", "cuda_mixed"])
def test_cached_delta_equals_four_energies_cross_pme(ala2, platform, precision, tol):
    aux = cross_aux(ala2)
    assert aux.cross == (ACTIVE[2],)
    graph = cross_graph(aux)
    beta = 1.0 / (KB * T)
    rng = np.random.default_rng(4)
    frames = [ala2.positions + rng.normal(0, 0.003, ala2.positions.shape) for _ in range(4)]
    ref = _context(aux, "Reference", "", ala2.box)
    ctx = _context(aux, platform, precision, ala2.box)

    def U(state, x):
        ref.setPositions(x * u.nanometer)
        aux.set_state(ref, graph.states[state])
        return ref.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

    phis = []
    for x in frames:
        ctx.setPositions(x * u.nanometer)
        aux.set_state(ctx, graph.states[0])
        phis.append(aux.phi(ctx))
    worst = 0.0
    for i in range(4):
        for j in range(i + 1, 4):
            direct = beta * (U(i, frames[j]) + U(j, frames[i]) - U(i, frames[i]) - U(j, frames[j]))
            cached = log_acceptance(graph.states[i].theta, graph.states[j].theta, phis[i], phis[j], beta)
            worst = max(worst, abs(cached - direct))
            assert abs(cached - direct) <= tol, (platform, precision, i, j, cached, direct)
    print(f"{platform} {precision}: worst |Delta_cached - Delta_direct(Reference)| = {worst:.2e}")
