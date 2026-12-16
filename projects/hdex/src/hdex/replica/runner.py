"""Hamiltonian replica exchange with cached Phi (plan Task 5).

Every replica has its own Context on the same AuxiliarySystem; the permutation ``state_of_replica`` says which
frozen state each replica is in. One iteration: propagate every replica ``steps_per_exchange`` steps, evaluate
Phi(x_r) once per replica (cached), attempt the matching-edge exchanges, apply the new states.

Phi cache key = (coordinate seq of the replica, graph_version, operator_version, bias_version); any change makes a
new evaluation (no hashes, plan D8).

Output per run() call (segment, named by its first iteration; an existing directory of that name is never
overwritten, the new one gets a suffix _1, _2, ...) in ``out_dir``:
  segment_<it0>/exchanges.csv   iteration,state_i,state_j,delta,accepted
  segment_<it0>/phi.csv         iteration,replica,state,phi_0,...,phi_{n-1}
  segment_<it0>/physical.dcd    the configuration in the physical state (state 0) after every iteration
                                (``topology`` given; otherwise physical.npy with shape (n_it, N, 3))
Checkpoint directory: state.json (iteration, permutation, exchange RNG state, versions, seqs, segment names) +
replica_<r>.chk (OpenMM Context checkpoints: coordinates, velocities, box) + system.xml (the auxiliary System; resume
requires the identical text). Written to <path>.tmp then renamed.
The Reference platform's checkpoint does not carry the integrator RNG (found 2026-12-15), so integrators are seeded
from (seed, first iteration of the segment, replica): two resumes from one checkpoint are bitwise identical; an
uninterrupted run uses a different (equally valid) Langevin noise stream after that point.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path
from typing import Any, Optional, Protocol

import numpy as np
import openmm
import openmm.unit as u

from ..errors import CheckpointError
from ..operators.auxiliary import AuxiliarySystem
from .exchange import exchange_step
from .graph import ReplicaGraph

KB = 0.00831446261815324  # kJ/mol/K (OpenMM's MOLAR_GAS_CONSTANT_R / 1000)


class ReplicaExecutor(Protocol):
    """Subset of openmm_MPS ``hremd_mps.base.ReplicaExecutor`` (docs/AUDIT_2026-12-15.md §3)."""

    def map(self, task, replica_ids, *other_args, phase: Optional[str] = None, send_results_to: Any = "all",
            **kwargs): ...

    def broadcast(self, obj: Any, root: int = 0) -> Any: ...

    def shutdown(self) -> None: ...


class SerialExecutor:
    def map(self, task, replica_ids, *other_args, phase=None, send_results_to="all", **kwargs):
        return [task(r, *other_args, **kwargs) for r in replica_ids]

    def broadcast(self, obj, root=0):
        return obj

    def shutdown(self):
        pass

    def worker_info(self):
        return {"rank": 0, "size": 1}


def _integrator_seed(seed: int, iteration: int, replica: int) -> int:
    """Deterministic, positive 31-bit seed (0 would make OpenMM pick a random one)."""
    ss = np.random.SeedSequence([int(seed), int(iteration) + 1, int(replica)])  # iteration -1: initial velocities
    return int(ss.generate_state(1, dtype=np.uint32)[0] % 2147483646) + 1


def _rng_state_to_json(rng: np.random.Generator) -> dict:
    st = rng.bit_generator.state
    return json.loads(json.dumps(st, default=int))


class ReplicaRunner:
    def __init__(self, aux: AuxiliarySystem, graph: ReplicaGraph, steps_per_exchange: int, temperature_K: float,
                 platform: str, executor: ReplicaExecutor, seed: int, *, positions_nm=None, box_nm=None,
                 out_dir=None, topology=None, timestep_ps: float = 0.002, friction_per_ps: float = 1.0,
                 platform_properties: dict | None = None, _restore: dict | None = None):
        graph.validate(aux.domain)
        self.aux = aux
        self.graph = graph
        self.steps = int(steps_per_exchange)
        self.T = float(temperature_K)
        self.beta = 1.0 / (KB * self.T)
        self.platform = platform
        self.executor = executor
        self.seed = int(seed)
        self.topology = topology
        self.timestep_ps = float(timestep_ps)
        self.friction = float(friction_per_ps)
        self.props = dict(platform_properties or {})
        self.out_dir = Path(out_dir) if out_dir is not None else None
        k = graph.n_states
        self.n_replicas = k
        self.contexts = []
        plat = openmm.Platform.getPlatformByName(platform)
        it_start = 0 if _restore is None else int(_restore["iteration"])
        for r in range(k):
            integ = openmm.LangevinMiddleIntegrator(self.T * u.kelvin, self.friction / u.picosecond,
                                                   self.timestep_ps * u.picoseconds)
            # Reference checkpoints do not carry the integrator RNG: seed from (seed, start iteration, replica), so a
            # resumed segment gets its own noise stream and two resumes from one checkpoint are identical
            integ.setRandomNumberSeed(_integrator_seed(self.seed, it_start, r))
            self.contexts.append(openmm.Context(aux.system, integ, plat, self.props))
        if _restore is None:
            if positions_nm is None or box_nm is None:
                raise ValueError("positions_nm and box_nm are required for a new run")
            self.rng = np.random.default_rng(self.seed)
            self.iteration = 0
            self.state_of_replica = np.arange(k)
            self.coord_seq = np.zeros(k, dtype=np.int64)
            self.segments: list[int] = []
            for r, c in enumerate(self.contexts):
                c.setPeriodicBoxVectors(*[openmm.Vec3(*row) for row in np.asarray(box_nm, float)])
                c.setPositions(np.asarray(positions_nm, float) * u.nanometer)
                c.setVelocitiesToTemperature(self.T * u.kelvin, _integrator_seed(self.seed, -1, r))
        else:
            self.rng = np.random.default_rng()
            self.rng.bit_generator.state = _restore["rng"]
            self.iteration = int(_restore["iteration"])
            self.state_of_replica = np.array(_restore["state_of_replica"], dtype=np.int64)
            self.coord_seq = np.array(_restore["coord_seq"], dtype=np.int64)
            self.segments = list(_restore["segments"])
            for r, c in enumerate(self.contexts):
                c.loadCheckpoint(_restore["chk"][r])
        self._apply_states()
        self._phi_cache: dict[int, tuple[tuple, np.ndarray]] = {}
        self.n_phi_evaluations = 0

    # ------------------------------------------------------------------ internals
    def _apply_states(self):
        for r, c in enumerate(self.contexts):
            self.aux.set_state(c, self.graph.states[int(self.state_of_replica[r])])

    def _cache_key(self, r):
        s = self.graph.states[int(self.state_of_replica[r])]
        return (int(self.coord_seq[r]), self.graph.graph_version, s.operator_version, s.bias_version)

    def phi(self, r: int) -> np.ndarray:
        key = self._cache_key(r)
        hit = self._phi_cache.get(r)
        if hit is not None and hit[0] == key:
            return hit[1]
        v = self.aux.phi(self.contexts[r])
        self.n_phi_evaluations += 1
        self._phi_cache[r] = (key, v)
        return v

    def _propagate(self, r: int):
        self.contexts[r].getIntegrator().step(self.steps)
        self.coord_seq[r] += 1
        return None

    # ------------------------------------------------------------------ public
    def run(self, n_iterations: int) -> None:
        it0 = self.iteration
        seg = None
        if self.out_dir is not None:
            # never overwrite: a segment with the same first iteration (an abandoned branch) keeps its files
            name = f"segment_{it0:08d}"
            n = 1
            while (self.out_dir / name).exists():
                name = f"segment_{it0:08d}_{n}"
                n += 1
            seg = self.out_dir / name
            seg.mkdir(parents=True)
            fx = open(seg / "exchanges.csv", "w", newline="")
            fp = open(seg / "phi.csv", "w", newline="")
            wx, wp = csv.writer(fx), csv.writer(fp)
            wx.writerow(["iteration", "state_i", "state_j", "delta", "accepted"])
            wp.writerow(["iteration", "replica", "state"] + [f"phi_{a}" for a in range(len(self.aux.active))])
            dcd, frames = None, []
            if self.topology is not None:
                from openmm.app import DCDFile

                fd = open(seg / "physical.dcd", "wb")
                dcd = DCDFile(fd, self.topology, self.timestep_ps * self.steps)
            self.segments.append(name)
        try:
            for _ in range(int(n_iterations)):
                self.executor.map(self._propagate, list(range(self.n_replicas)))
                phis = np.array([self.phi(r) for r in range(self.n_replicas)])
                if not np.all(np.isfinite(phis)):
                    raise FloatingPointError(f"non-finite Phi at iteration {self.iteration}: {phis}")
                recs = exchange_step(self.graph, self.state_of_replica, phis, self.beta, self.rng, self.iteration)
                self._apply_states()
                if seg is not None:
                    for rec in recs:
                        wx.writerow([rec.iteration, rec.state_i, rec.state_j, repr(rec.delta), int(rec.accepted)])
                    for r in range(self.n_replicas):
                        wp.writerow([self.iteration, r, int(self.state_of_replica[r])] + [repr(float(v)) for v in phis[r]])
                    r0 = int(np.flatnonzero(self.state_of_replica == 0)[0])
                    st = self.contexts[r0].getState(getPositions=True)
                    if dcd is not None:
                        dcd.writeModel(st.getPositions(), periodicBoxVectors=st.getPeriodicBoxVectors())
                    else:
                        frames.append(st.getPositions(asNumpy=True).value_in_unit(u.nanometer))
                self.iteration += 1
        finally:
            if seg is not None:
                fx.close()
                fp.close()
                if dcd is not None:
                    fd.close()
                elif frames:
                    np.save(seg / "physical.npy", np.array(frames))

    def checkpoint(self, path) -> None:
        path = Path(path)
        tmp = path.with_name(path.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        meta = {
            "format": 1,
            "iteration": self.iteration,
            "state_of_replica": [int(s) for s in self.state_of_replica],
            "coord_seq": [int(s) for s in self.coord_seq],
            "rng": _rng_state_to_json(self.rng),
            "graph_version": self.graph.graph_version,
            "states": [{"state_id": s.state_id, "theta": [float(t) for t in s.theta],
                        "operator_version": s.operator_version, "bias_version": s.bias_version}
                       for s in self.graph.states],
            "edges": [list(e) for e in self.graph.edges],
            "active": [str(k) for k in self.aux.active],
            "n_atoms": self.aux.system.getNumParticles(),
            "steps_per_exchange": self.steps,
            "temperature_K": self.T,
            "timestep_ps": self.timestep_ps,
            "friction_per_ps": self.friction,
            "platform": self.platform,
            "platform_properties": self.props,
            "seed": self.seed,
            "segments": self.segments,
        }
        for r, c in enumerate(self.contexts):
            (tmp / f"replica_{r}.chk").write_bytes(c.createCheckpoint())
        # full auxiliary System; resume requires it to be identical (text comparison, no hash: plan D8)
        (tmp / "system.xml").write_text(openmm.XmlSerializer.serialize(self.aux.system))
        (tmp / "state.json").write_text(json.dumps(meta, indent=1))
        if path.exists():
            old = path.with_name(path.name + ".old")
            if old.exists():
                shutil.rmtree(old)
            os.replace(path, old)
            os.replace(tmp, path)
            shutil.rmtree(old)
        else:
            os.replace(tmp, path)

    @classmethod
    def resume(cls, path, aux: AuxiliarySystem, executor: ReplicaExecutor | None = None, out_dir=None,
               topology=None) -> "ReplicaRunner":
        path = Path(path)
        meta = json.loads((path / "state.json").read_text())
        if meta.get("format") != 1:
            raise CheckpointError("HDX-CKPT-001", f"unknown checkpoint format {meta.get('format')}")
        if meta["active"] != [str(k) for k in aux.active] or meta["n_atoms"] != aux.system.getNumParticles():
            raise CheckpointError("HDX-CKPT-001", "checkpoint was written for a different auxiliary system "
                                  f"(active {meta['active']} vs {[str(k) for k in aux.active]})")
        saved = (path / "system.xml").read_text()
        now = openmm.XmlSerializer.serialize(aux.system)
        if saved != now:
            a, b = saved.splitlines(), now.splitlines()
            line = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            raise CheckpointError("HDX-CKPT-001", "the auxiliary System differs from the one in the checkpoint "
                                  f"(first difference at line {line + 1} of system.xml: {a[line:line + 1]} vs "
                                  f"{b[line:line + 1]})")
        from ..operators.auxiliary import AuxiliaryState

        states = tuple(AuxiliaryState(s["state_id"], s["theta"], s["operator_version"], s["bias_version"])
                       for s in meta["states"])
        graph = ReplicaGraph(states, tuple(tuple(e) for e in meta["edges"]), meta["graph_version"])
        restore = dict(meta)
        restore["chk"] = [(path / f"replica_{r}.chk").read_bytes() for r in range(len(states))]
        return cls(aux, graph, meta["steps_per_exchange"], meta["temperature_K"], meta["platform"],
                   executor or SerialExecutor(), meta["seed"], out_dir=out_dir, topology=topology,
                   timestep_ps=meta["timestep_ps"], friction_per_ps=meta["friction_per_ps"],
                   platform_properties=meta["platform_properties"], _restore=restore)
