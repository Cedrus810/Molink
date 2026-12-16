"""Task 5 (M3): HREX runner on ala2 (Reference platform): cached Delta vs four full energies, checkpoint / resume."""

from __future__ import annotations

import json

import numpy as np
import openmm
import openmm.unit as u
import pytest

from hdex.errors import CheckpointError
from hdex.ir.channels import ChannelKey as K
from hdex.ir.channels import ChannelKind as CK
from hdex.ir.decompose import decompose_system
from hdex.ir.groups import GroupMap
from hdex.operators.auxiliary import AuxiliaryState, FeasibleDomain, build_auxiliary_system
from hdex.replica.exchange import log_acceptance
from hdex.replica.graph import ReplicaGraph
from hdex.replica.runner import KB, ReplicaRunner, SerialExecutor

ACTIVE = [K(CK.TORSION, ("P", "L")), K(CK.LJ_ATTR, ("P", "L")), K(CK.ELEC, ("L",))]
FAST = ACTIVE[:2]  # runner tests: derivative channels only (rank-1 ELEC Phi needs Reference PME probes, slow)
T = 300.0
DELTA_REL = 1e-11  # |Delta_cached - Delta_direct| <= DELTA_REL * beta * sum|U|  (POLICY.md "HREX Delta")


def ala2_aux(ts, active=ACTIVE):
    g = GroupMap.from_selections(ts.topology, residues={"P": [0, 2], "L": [1]}, rest="W")
    d = decompose_system(ts.system, g)
    n = len(build_auxiliary_system(ts.system, d, active).active)
    return build_auxiliary_system(ts.system, d, active, FeasibleDomain(np.full(n, -0.9), np.full(n, 1.0)))


def ala2_graph(aux):
    elec = {"L": 0.9} if aux.scaled_groups else {}
    elec2 = {"L": 0.8} if aux.scaled_groups else {}
    th = [
        aux.theta_from(),
        aux.theta_from(values={ACTIVE[0]: -0.3}),
        aux.theta_from(elec_scales=elec, values={ACTIVE[0]: -0.5, ACTIVE[1]: -0.2}),
        aux.theta_from(elec_scales=elec2, values={ACTIVE[0]: -0.7, ACTIVE[1]: -0.4}),
    ]
    return ReplicaGraph(tuple(AuxiliaryState(i, t) for i, t in enumerate(th)), ((0, 1), (1, 2), (2, 3)), 1)


def test_cached_delta_equals_four_energies(ala2):
    aux = ala2_aux(ala2)
    graph = ala2_graph(aux)
    beta = 1.0 / (KB * T)
    rng = np.random.default_rng(4)
    frames = [ala2.positions + rng.normal(0, 0.003, ala2.positions.shape) for _ in range(4)]
    ctx = openmm.Context(aux.system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    ctx.setPeriodicBoxVectors(*[openmm.Vec3(*r) for r in ala2.box])

    def U(state, x):
        ctx.setPositions(x * u.nanometer)
        aux.set_state(ctx, graph.states[state])
        return ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

    phis = []
    for x in frames:
        ctx.setPositions(x * u.nanometer)
        phis.append(aux.phi(ctx))
    for i in range(4):
        for j in range(i + 1, 4):
            xi, xj = frames[i], frames[j]
            us = [U(i, xj), U(j, xi), U(i, xi), U(j, xj)]
            direct = beta * (us[0] + us[1] - us[2] - us[3])
            cached = log_acceptance(graph.states[i].theta, graph.states[j].theta, phis[i], phis[j], beta)
            assert abs(cached - direct) <= DELTA_REL * beta * sum(abs(v) for v in us), (i, j, cached, direct)


def _run(ala2, tmp_path, name, n_it, resume_from=None):
    aux = ala2_aux(ala2, FAST)
    if resume_from is None:
        r = ReplicaRunner(aux, ala2_graph(aux), 3, T, "Reference", SerialExecutor(), seed=7,
                          positions_nm=ala2.positions, box_nm=ala2.box, out_dir=tmp_path / name, topology=ala2.topology)
    else:
        r = ReplicaRunner.resume(resume_from, aux, out_dir=tmp_path / name, topology=ala2.topology)
    r.run(n_it)
    return r


def _exchanges(path):
    return (path / "exchanges.csv").read_text()


def test_checkpoint_resume_bitwise(ala2, tmp_path):
    r = _run(ala2, tmp_path, "first", 3)
    r.checkpoint(tmp_path / "chk")
    meta = json.loads((tmp_path / "chk" / "state.json").read_text())
    assert meta["iteration"] == 3 and meta["graph_version"] == 1 and meta["segments"] == ["segment_00000000"]
    a = _run(ala2, tmp_path, "resume_a", 4, resume_from=tmp_path / "chk")
    b = _run(ala2, tmp_path, "resume_b", 4, resume_from=tmp_path / "chk")
    assert a.iteration == b.iteration == 7 and a.segments == ["segment_00000000", "segment_00000003"]
    sa, sb = tmp_path / "resume_a" / "segment_00000003", tmp_path / "resume_b" / "segment_00000003"
    assert _exchanges(sa) == _exchanges(sb)
    assert (sa / "phi.csv").read_text() == (sb / "phi.csv").read_text()
    assert np.array_equal(a.state_of_replica, b.state_of_replica)
    assert a.rng.bit_generator.state == b.rng.bit_generator.state
    for ca, cb in zip(a.contexts, b.contexts):
        pa = ca.getState(getPositions=True).getPositions(asNumpy=True)._value
        pb = cb.getState(getPositions=True).getPositions(asNumpy=True)._value
        assert np.array_equal(pa, pb)


def test_resume_rejects_other_aux(ala2, tmp_path):
    r = _run(ala2, tmp_path, "x", 1)
    r.checkpoint(tmp_path / "chk")
    g = GroupMap.from_selections(ala2.topology, residues={"P": [0, 2], "L": [1]}, rest="W")
    d = decompose_system(ala2.system, g)
    other = build_auxiliary_system(ala2.system, d, [K(CK.TORSION, ("P", "L"))], FeasibleDomain([-0.9], [1.0]))
    with pytest.raises(CheckpointError, match="HDX-CKPT-001"):
        ReplicaRunner.resume(tmp_path / "chk", other)


def test_phi_cache_one_evaluation_per_replica(ala2, tmp_path):
    r = _run(ala2, tmp_path, "c", 2)
    assert r.n_phi_evaluations == 2 * r.n_replicas
    r.phi(0)
    assert r.n_phi_evaluations == 2 * r.n_replicas  # same coordinates: cache hit


def test_resume_rejects_changed_parameters(ala2, tmp_path):
    """Same atoms and channel names, one torsion barrier changed: the checkpoint must not be accepted."""
    r = _run(ala2, tmp_path, "x", 1)
    r.checkpoint(tmp_path / "chk")
    s = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(ala2.system))
    tor = [f for f in s.getForces() if isinstance(f, openmm.PeriodicTorsionForce)][0]
    p = tor.getTorsionParameters(0)
    tor.setTorsionParameters(0, *p[:6], p[6] * 1.01)
    g = GroupMap.from_selections(ala2.topology, residues={"P": [0, 2], "L": [1]}, rest="W")
    d = decompose_system(s, g)
    n = len(FAST)
    other = build_auxiliary_system(s, d, FAST, FeasibleDomain(np.full(n, -0.9), np.full(n, 1.0)))
    with pytest.raises(CheckpointError, match="differs"):
        ReplicaRunner.resume(tmp_path / "chk", other)


def test_resume_does_not_overwrite_segment(ala2, tmp_path):
    r = _run(ala2, tmp_path, "o", 2)
    r.checkpoint(tmp_path / "chk")
    r.run(1)  # branch 1 writes segment_00000002
    first = (tmp_path / "o" / "segment_00000002" / "exchanges.csv").read_text()
    b = _run(ala2, tmp_path, "o", 1, resume_from=tmp_path / "chk")  # branch 2, same out_dir and start
    assert (tmp_path / "o" / "segment_00000002" / "exchanges.csv").read_text() == first
    assert b.segments[-1] == "segment_00000002_1" and (tmp_path / "o" / "segment_00000002_1").is_dir()
