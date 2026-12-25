"""Sidecar-driven segment loop (extracted from openmm-ES `runtime/openmm_torchforce.py` SidecarRunner,
2026-11-18 snapshot, see EXTRACTION.md; method code stripped per docs/RUNTIME_DESIGN.md §7.4 — the MetaD
object is replaced by the MethodSpec declaration plus the Readout / CommitTarget / Identity interfaces).

SegmentRunner whose parameter updates come from a separate Sidecar process (docs/protocol.md,
docs/physics_contract.md §4, §5). The local schedule evaluation of SegmentRunner is not used: the Sidecar
method computes the targets (global parameters for path A, tables for path B methods).

At every boundary b the CV sample (step, time, version used, CVs, update flag) is sent to the Sidecar. Update
boundaries are the start of a fresh run and every update_stride-th segment boundary after it, counted in segments
(so a start step that is not a multiple of n, or a short last segment, changes nothing); the counter is
checkpointed.

Commit point (lag, from MethodSpec):
  lag 0 (path A methods): the target computed from the sample at b is committed at b and governs (b, b + n].
  lag 1 (table methods, decision D1 = PLUMED): the force at R_b still uses the old table (the hill of b is added
          after the forces of step b), so the MD runs step(1) first and commits at b + 1; the hill of b governs
          from b + 1. The Sidecar works during that step.
  strict: at update boundaries the MD waits for RESULT(b) before the commit. Checkpoints wait for the Sidecar
          checkpoint at b (joint checkpoint).
  async:  the MD never waits at boundaries; it commits the newest RESULT received so far and records
          produced_at_step. Checkpoints persist the pending messages instead of waiting, unless the Sidecar is
          more than K = sidecar.max_lag_checkpoints checkpoints behind (backpressure, decision D4; default 1,
          None = no bound). A Sidecar gone for good stops the run at the next checkpoint (SidecarError).
The start of a fresh run (READY + initial RESULT = version 0) and the end of the run (final Sidecar checkpoint)
are sync points in both modes. Every wait is recorded in sidecar_sync.jsonl.

Checkpoints (protocol esc.v2, decision D3): state.json carries the Sidecar state from CHECKPOINT_DONE, the active
tables, and a commit still pending at b + 1 (lag 1); the Sidecar keeps no files of its own that a resume needs.

launch=True: the runner launches the Sidecar (SidecarProcess; durable dir sidecar_outdir, default outdir/sidecar;
work dir under sidecar_work_base, default /dev/shm) and relaunches it up to max_relaunches times if it exits.
launch=False: connect to a Sidecar started elsewhere at `endpoint`.

schedule (2026-12-22, docs/DESIGN_2026-12-18_DECLARATIVE_COMPOSITION_AND_AUTO_SCHEDULE.md §3.5): {report, update, save} as in
SegmentRunner instead of the segment grid. One sample per report or update step; it carries update = True on the update
steps, and only those commit (lag 1: at the step after). A periodic update must equal segment_steps * update_stride, the
period the methods know as their PACE; a list of update steps only with a method that has no such rule. Several walkers must
have the same schedule (part of the run layout the Sidecar compares).

config (duck-typed, e.g. the openmm-ES Config): `.extra["sidecar"]` options (method, update_stride,
max_lag_checkpoints, walkers), `.biases` (objects with a to_dict(), sent in HELLO) and `.to_dict()` (dumped into
the Sidecar's config.yaml and config.resolved.yaml). The method is declared by `spec` (MethodSpec).
"""
from __future__ import annotations

import copy
import json
import os
import time

import numpy as np
import openmm as mm

from .client import SidecarClient, SidecarError, SidecarStateConflict
from .client import _alive as _pid_alive
from .interfaces import MethodSpec
from .process import SidecarProcess, dump_config
from .segment import SegmentRunner, tables_file
from .transport import protocol as P
from .transport.zmq import default_endpoint

# diagnostics (S1 cost ledger, 2026-11-02): with OM_ES_TIMING set, SidecarRunner writes one line per waited RESULT to
# <outdir>/md_timing.jsonl (time.monotonic(), comparable with the Sidecar's timing.jsonl on the same host); off by default
TIMING = bool(os.environ.get("OM_ES_TIMING"))


class SidecarRunner(SegmentRunner):
    runner_kind = "sidecar"

    def __init__(self, context, target, readout, identity, segment_steps: int, outdir: str, *, spec: MethodSpec,
                 config, mode: str = "strict", run_id: str = "run", walker_id: int = 0,
                 sidecar_outdir: str | None = None, sidecar_work_base: str | None = None,
                 endpoint: str | None = None, launch: bool = True, max_relaunches: int = 3,
                 wait_timeout_s: float | None = None, **kw):
        opts0 = dict(config.extra.get("sidecar", {}) or {})
        n_walkers = int(opts0.get("walkers", 1))
        if n_walkers > 1:
            kw.setdefault("keep_checkpoints", 2)  # the launcher may resume every walker from the previous checkpoint
            # background checkpoint writing stays on (user 2026-11-06 "后台写就行"): when one walker fails the launcher
            # kills the others, whose newest background write may or may not have reached the disk; _checkpoint joins
            # the previous write before CHECKPOINT(c), so a common resume point always exists (it may be one earlier)
        super().__init__(context, target, readout, identity, segment_steps, outdir, run_id=run_id, config=config, **kw)
        self.n_walkers = n_walkers
        lp = os.environ.get("OM_ES_LAUNCHER_PID")  # set by multiwalker: walkers stop if the launcher dies
        self.launcher_pid = int(lp) if lp and n_walkers > 1 else None
        if n_walkers > 1:
            if endpoint is None or launch:
                raise ValueError(f"{n_walkers} walkers share one Sidecar: it is started by the launcher "
                                 "(multiwalker); give endpoint= and launch=False")
            if not 0 <= int(walker_id) < n_walkers:
                raise ValueError(f"walker_id {walker_id} not in 0..{n_walkers - 1}")
        if mode not in ("strict", "async"):
            raise ValueError(f"mode {mode!r}: 'strict' or 'async'")
        opts = dict(config.extra.get("sidecar", {}) or {})
        self.mode, self.walker_id = mode, int(walker_id)
        self.update_stride = int(opts.get("update_stride", 1))
        self.max_lag = opts.get("max_lag_checkpoints", 1)  # backpressure (protocol §5); strict / several walkers: 0
        if self.max_lag is not None and (not isinstance(self.max_lag, int) or self.max_lag < 0):
            raise ValueError(f"sidecar.max_lag_checkpoints {self.max_lag!r}: an integer >= 0, or null for no bound")
        self.sidecar_outdir = sidecar_outdir or os.path.join(outdir, "sidecar")
        self.sidecar_work_base = sidecar_work_base
        self.endpoint, self.launch = endpoint, launch
        self.method_name = opts.get("method", "schedule")
        self.max_relaunches, self.wait_timeout_s = max_relaunches, wait_timeout_s
        self.p_sync = os.path.join(outdir, "sidecar_sync.jsonl")
        self.cv_units = list(readout.cv_units)
        # ---- MethodSpec replaces the method code that used to live here (docs/RUNTIME_DESIGN.md §7.4)
        if not isinstance(spec, MethodSpec):
            raise TypeError(f"spec must be a MethodSpec, got {type(spec).__name__}")
        self.spec = spec
        if spec.name != self.method_name:
            raise ValueError(f"method spec {spec.name!r} != config sidecar.method {self.method_name!r}")
        if mode not in spec.modes:
            raise ValueError(f"sidecar method {spec.name!r} allows modes {tuple(spec.modes)}, got {mode!r}")
        if getattr(self, "local_schedule", None) is not None:
            raise ValueError(f"a local schedule is not applied when the Sidecar runs method {spec.name!r} "
                             "(one target source per Sidecar); remove the schedule or run it locally")
        if spec.lag not in (0, 1):
            raise ValueError(f"method lag {spec.lag!r} must be 0 or 1")
        if spec.lag == 1 and isinstance(self.integrator, mm.CustomIntegrator):
            self.log("WARNING: the lag-1 commit timing (D1) assumes forces are evaluated at the start of each step "
                     "(OpenMM's built-in integrators); check it for this CustomIntegrator")
        if spec.update_stride_rule is not None:
            spec.update_stride_rule(self.n, self.update_stride)
        if self.schedule is not None:
            period = self.schedule.periods.get("update")
            if "update" not in self.schedule.names():
                raise ValueError("schedule needs 'update' (the Sidecar method's commits)")
            if period is None and spec.update_stride_rule is not None:
                raise ValueError(f"method {spec.name!r} works on a fixed update period (update_stride_rule); schedule.update "
                                 "must be a period, not a list of steps")
            if period is not None and period != self.n * self.update_stride:
                raise ValueError(f"schedule.update {period} != segment_steps {self.n} * update_stride {self.update_stride} (the "
                                 "update period the Sidecar method is told)")
        self.lag = spec.lag
        self.client = self.process = None
        self.applied_step = None  # sample step of the last RESULT applied
        self.segment_index = 0    # segment boundaries since the start of the fresh run
        self.lag_pending = None   # lag 1: {"step": b, "update": bool, "update_id": int | None}, committed at b + 1
        self.ckpt_seqs = []       # (step, seq) of the CHECKPOINT messages not yet known to be covered (backpressure)
        self.ckpts_written = 0    # MD checkpoints written by this run() call
        self.wait_total = 0.0
        self._total = None

    def _connect(self) -> None:
        ep = self.endpoint or default_endpoint(self.run_id, self.walker_id)
        if self.launch:
            self.process = SidecarProcess(self.config, self.sidecar_outdir, ep, self.run_id, self.walker_id,
                                          work_base=self.sidecar_work_base)
        self.client = SidecarClient(ep, self.run_id, self.walker_id, cv_names=self.readout.cv_names,
                                    segment_steps=self.n, update_stride=self.update_stride,
                                    method=self.method_name,
                                    biases=[b.to_dict() for b in self.config.biases], mode=self.mode,
                                    process=self.process, max_relaunches=self.max_relaunches,
                                    wait_timeout_s=self.wait_timeout_s, log=self.log,
                                    shape={"checkpoint_every": self.checkpoint_every, "start_step": self.start_step,
                                           "total_steps": self._total,
                                           **({"schedule": self.schedule.spec()} if self.schedule is not None else {})}
                                    if self.n_walkers > 1 else None,
                                    parent_pid=self.launcher_pid)

    def _sync(self, step: int, what: str, wait_s: float, **extra) -> None:
        self.wait_total += wait_s
        self._append(self.p_sync, json.dumps({"step": step, "what": what, "wait_s": round(wait_s, 6),
                                              "incarnation": self.client.incarnation, **extra}) + "\n")

    def _send_sample(self, step: int, t: float, s, initial: bool, update: bool) -> None:
        extra = {"aux": {"lambda": [float(x) for x in self.last_aux]}} if self.aux is not None else {}
        if self.last_metric is not None:
            extra["metric"] = [[float(v) for v in row] for row in self.last_metric]
        self.client.send(P.CV_SAMPLE, step, sim_time_ps=float(t), bias_version_used=self.version,
                         cv=[float(x) for x in s], cv_units=self.cv_units, initial=initial, update=update, **extra)
        if TIMING and update:
            self._tm = {"step": step, "sample_sent": time.monotonic()}

    def _wait_result(self, step: int, sync_step: int | None = None) -> dict:
        tm = getattr(self, "_tm", None) if TIMING else None
        if tm is not None and tm["step"] == step:
            tm["wait_start"] = time.monotonic()
        w = self.client.wait(lambda: step in self.client.results, f"RESULT step {step}", want=("result", step))
        if tm is not None and tm["step"] == step:
            tm["result_in"] = time.monotonic()
        self._sync(step if sync_step is None else sync_step, "RESULT", w)
        return self.client.results[step]

    def _timing_commit(self, step: int) -> None:
        tm = getattr(self, "_tm", None)
        if tm is not None and tm["step"] == step and "result_in" in tm:
            tm["committed"] = time.monotonic()
            self._append(os.path.join(self.outdir, "md_timing.jsonl"), json.dumps(tm) + "\n")
            self._tm = None

    def _record_version(self, step: int, r: dict) -> None:
        rec = {"version": self.version, "step": step, "parameters": self.target.parameters(self.context),
               "update_id": r["update_id"], "produced_at_step": r["step"]}
        summary = self.spec.version_summary(r) if self.spec.version_summary is not None else None
        if summary:  # tables are too large for the version log; the Sidecar summary says what it is
            rec["tables"] = summary
        self._append(self.p_versions, json.dumps(rec) + "\n")
        self.client.send(P.COMMITTED, step, version=self.version, update_id=r["update_id"], produced_at_step=r["step"])

    def _set_target(self, params: dict) -> bool:
        """Set global parameters and tables that differ from the current ones; True if anything changed."""
        if not params:
            return False
        tnames = set(getattr(self.target, "tables", None) or {})
        changed = False
        current = self.target.parameters(self.context)
        diff = {g: v for g, v in params.items() if g not in tnames and current[g] != v}
        if diff:
            self.target.set_parameters(self.context, diff)
            changed = True
        for tname in tnames:
            if tname in params and not P.same_value(params[tname], self.target.tables.get(tname)):  # ndarray (C1)
                self.target.set_table(self.context, tname, params[tname])
                changed = True
        return changed

    def _apply(self, r: dict, step: int) -> None:
        self.applied_step = r["step"]
        for k in [k for k in self.client.results if k < r["step"]]:  # applied or superseded: drop (tables are big)
            del self.client.results[k]
        if self._set_target(r["parameters"]):
            self.version += 1
            self._record_version(step, r)

    # ---- SegmentRunner hooks
    def _fresh(self, step: int) -> int:
        self.start_step = step
        self._connect()
        if self.config is not None:
            dump_config(self.config, os.path.join(self.outdir, "config.resolved.yaml"))
        with open(self.p_colvar, "w") as fh:
            fh.write("#! FIELDS step time_ps bias_version " + " ".join(self.readout.cv_names + self._aux_names()) + "\n")
        open(self.p_sync, "w").close()
        if self.p_events is not None:
            with open(self.p_events, "w") as fh:
                fh.write("step,event,note\n")
        self._sync(step, "READY", self.client.open(None, 0, 0, ()))
        s, t = self._readout()
        if self.spec.boundary_check is not None:
            self.spec.boundary_check(s, step)
        self.version = 0
        self.segment_index = 0
        self.lag_pending = None
        self.ckpt_seqs, self.ckpts_written = [], 0
        self._send_sample(step, t, s, initial=True, update=True)
        r = self._wait_result(step)
        self._set_target(r["parameters"])
        self.applied_step = step
        with open(self.p_versions, "w"):
            pass
        self._record_version(step, r)  # version 0 = initial parameters incl. the Sidecar target at the start step
        self._append(self.p_colvar, self._format_row(step, t, self.version, list(s) + list(self.last_aux)))
        self._traj_start(step)
        if self.n_walkers > 1:  # every walker has a checkpoint from the start on (common resume point; review P2-5)
            self._checkpoint(step)
        self.log(f"start run {self.run_id} at step {step} with sidecar ({self.mode}), segment {self.n} steps, "
                 f"update_stride {self.update_stride}, commit lag {self.lag}, params {self.target.parameters(self.context)}")
        return step

    def _validate_resume(self, st: dict) -> None:
        """resume_from (2026-12-07): also read the arrays the older checkpoint names (tables_<step>.npz; a copy, st
        itself stays JSON). state.json before 2026-11-27 has no tables_file: nothing more to read."""
        if "sidecar" not in st:
            raise ValueError("not written by a SidecarRunner (no 'sidecar' block)")
        super()._validate_resume(st)
        _load_checkpoint_arrays(self.outdir, copy.deepcopy(st["sidecar"]))

    def _resume(self, st: dict) -> int:
        if "sidecar" not in st:
            raise ValueError(f"{self.p_state} was not written by a SidecarRunner (no 'sidecar' block)")
        # 2026-12-16 (P0.2): read the arrays before super()._resume truncates colvar / versions (a broken
        # tables_<step>.npz of a state.json without recorded digests used to surface only after the truncation)
        _load_checkpoint_arrays(self.outdir, copy.deepcopy(st["sidecar"]))
        step = super()._resume(st)
        sc = st["sidecar"]
        _load_checkpoint_arrays(self.outdir, sc)  # 2026-11-27 C2: tables_<step>.npz back into the state (old: no-op)
        for tname, values in (sc.get("tables") or {}).items():  # active tables are MD state: not in the OpenMM checkpoint
            self.target.set_table(self.context, tname, values)
        self._connect()
        self.applied_step = sc["applied_step"]
        self.segment_index = sc["segment_index"]
        self.lag_pending = sc.get("lag_pending")
        # checkpoints the Sidecar had not covered before the MD checkpoint still count for backpressure
        self.ckpt_seqs = [(m["step"], m["seq"]) for m in sc["pending"] if m["message"] == P.CHECKPOINT]
        self.ckpts_written = 0
        w = self.client.open(sc["ckpt_step"], sc["ckpt_seq"], sc["seq"], sc["pending"], resume_state=sc["state"])
        self._sync(step, "READY", w)
        # READY's target was put into client.results by the client. Strict only: in async (several walkers) the
        # update_id counts every walker's sample and is not reproducible per walker (review P1-1)
        lp = self.lag_pending
        if self.mode == "strict" and lp is not None and lp["update_id"] is not None \
                and lp["step"] in self.client.results \
                and self.client.results[lp["step"]]["update_id"] != lp["update_id"]:
            raise SidecarStateConflict(f"pending commit of step {lp['step']}: update_id {lp['update_id']} in the MD "
                                       f"checkpoint, the Sidecar state gives {self.client.results[lp['step']]['update_id']}")
        return step

    def _truncate(self, step: int, version: int) -> None:
        super()._truncate(step, version)
        if os.path.exists(self.p_sync):
            keep = [l for l in open(self.p_sync) if l.strip() and json.loads(l)["step"] <= step]
            open(self.p_sync, "w").writelines(keep)

    def _boundary(self, step: int) -> None:
        if self.launcher_pid is not None and not _pid_alive(self.launcher_pid):
            raise SidecarError(f"the launcher (pid {self.launcher_pid}) of the walkers is gone; stopping walker "
                               f"{self.walker_id} at step {step}")
        s, t = self._readout()
        if self.spec.boundary_check is not None:  # before anything is written or sent: the last checkpoint stays a clean resume point
            self.spec.boundary_check(s, step)
        self._append(self.p_colvar, self._format_row(step, t, self.version, list(s) + list(self.last_aux)))  # version in force at R_step
        self._traj_frame(step)
        if (step - self.start_step) % self.n == 0:  # a boundary on the segment grid
            self.segment_index += 1
            update = self.segment_index % self.update_stride == 0
        else:  # the end of a short last segment (only at the end of a run)
            # Table methods deposit only on their PACE grid (PLUMED: step % PACE == 0); path A with stride 1 applies
            # the schedule at every boundary, like the local SegmentRunner
            update = self.lag == 0 and self.update_stride == 1
        self._send_sample(step, t, s, initial=False, update=update)
        if self.lag:  # committed at step + 1, after the force at R_step (see _advance)
            self.lag_pending = {"step": step, "update": update, "update_id": None}
            self.client.poll()
            return
        if self.mode == "strict":
            if update:
                self._apply(self._wait_result(step), step)
                if TIMING:
                    self._timing_commit(step)
            else:
                self.client.poll()
        else:
            self._commit_newest(step)

    @property
    def _schedule_loop(self):
        return SidecarRunner._run

    def _scheduled_events(self, step: int, evs: list) -> None:
        """schedule given: the report / update events of one step (see the module docstring); same order of readout, row,
        sample and commit as _boundary."""
        if self.launcher_pid is not None and not _pid_alive(self.launcher_pid):
            raise SidecarError(f"the launcher (pid {self.launcher_pid}) of the walkers is gone; stopping walker "
                               f"{self.walker_id} at step {step}")
        report, update = "report" in evs, "update" in evs
        if not (report or update):
            return
        s, t = self._readout()
        if self.spec.boundary_check is not None:
            self.spec.boundary_check(s, step)
        if report:
            self._append(self.p_colvar, self._format_row(step, t, self.version, list(s) + list(self.last_aux)))
            self._traj_frame(step)
            self._append(self.p_events, f"{step},report,\n")
        self.segment_index += update
        self._send_sample(step, t, s, initial=False, update=update)
        if not update:
            self.client.poll()
            return
        if self.lag:
            self.lag_pending = {"step": step, "update": True, "update_id": None}
            self.client.poll()
        elif self.mode == "strict":
            self._apply(self._wait_result(step), step)
            if TIMING:
                self._timing_commit(step)
        else:
            self._commit_newest(step)
        self._append(self.p_events, f"{step},update,\n")

    def _aux_names(self) -> list:
        return list(self.aux.aux_names) if self.aux is not None else []

    def _commit_newest(self, step: int) -> None:
        self.client.poll()
        newer = [k for k in self.client.results if self.applied_step is None or k > self.applied_step]
        if newer:
            self._apply(self.client.results[max(newer)], step)

    def _advance(self, n: int) -> None:
        lp = self.lag_pending
        if lp is None:
            self.integrator.step(n)
            return
        b = lp["step"]
        self.integrator.step(1)  # force at R_b with the table in force before hill b (PLUMED order)
        if TIMING and getattr(self, "_tm", None) is not None and self._tm["step"] == b:
            self._tm["step1_returned"] = time.monotonic()
        if self.mode == "strict":
            if lp["update"]:
                self._apply(self._wait_result(b, sync_step=b + 1), b + 1)
                if TIMING:
                    self._timing_commit(b)
            else:
                self.client.poll()
        else:
            self._commit_newest(b + 1)
        self.lag_pending = None
        if n > 1:
            self.integrator.step(n - 1)

    def _checkpoint(self, step: int, scheduled: bool = True) -> None:
        final = self._total is not None and step >= self._total
        # the previous checkpoint is on disk before this one is announced: once the Sidecar's checkpoint `step` exists,
        # every walker has the previous one, as with synchronous writes (protocol §7 common resume point)
        self._join_writer()
        m = self.client.send(P.CHECKPOINT, step)
        self.ckpt_seqs.append((step, m["seq"]))
        # several walkers: async checkpoints are sync points too, so the walkers stay within one checkpoint interval
        # of each other (they keep two checkpoints) and the shared Sidecar never holds a walker for long (review P1-3)
        if self.mode == "strict" or self.n_walkers > 1 or (final and not self.client.gone):
            w = self.client.wait(lambda: step in self.client.done, f"CHECKPOINT_DONE step {step}",
                                 want=("done", step), allow_gone=self.mode == "async")
            self._sync(step, "CHECKPOINT_DONE", w)
        else:
            self.client.poll()
            self._backpressure(step)
        self.ckpt_seqs = [(s, q) for s, q in self.ckpt_seqs if q > self.client.sc_ckpt[1]]
        lp = self.lag_pending
        if self.mode == "strict" and lp is not None and lp["update"] and lp["step"] == step and step in self.client.results:
            lp["update_id"] = self.client.results[step]["update_id"]  # RESULT(b) precedes DONE(b) on the connection
        super()._checkpoint(step, scheduled)
        self.ckpts_written += 1
        if self.client.gone:  # async only (strict raised when it happened); decision D4: stop with a bounded backlog
            self._join_writer()   # the checkpoint with the pending buffer is on disk before the error
            raise SidecarError(f"the sidecar is gone (relaunches used up); MD checkpoint written at step {step} with "
                               f"{len(self.client.pending)} pending messages (last sidecar checkpoint: step "
                               f"{self.client.sc_ckpt[0]}). Run the same command again to resume: a new sidecar "
                               f"receives the pending messages")

    def _backpressure(self, step: int) -> None:
        """async, one walker (protocol §5, decision D4): the Sidecar may lag at most K = max_lag_checkpoints MD
        checkpoints. Every queue (Sidecar lanes, sockets) lies inside the pending buffer, which then never exceeds
        (K + 1) checkpoint intervals of messages."""
        k = self.max_lag
        if k is None or self.client.gone or len(self.ckpt_seqs) <= k:
            return
        bstep, bseq = self.ckpt_seqs[-1 - k]
        if self.client.sc_ckpt[1] >= bseq:
            return
        n = len(self.client.pending)
        w = self.client.wait(lambda: self.client.sc_ckpt[1] >= bseq,
                             f"CHECKPOINT_DONE step {bstep} (backpressure: sidecar more than {k} checkpoints behind)",
                             want=("done", bstep), allow_gone=True)
        self._sync(step, "BACKPRESSURE", w, behind=bstep, pending=n)

    def _extra_state(self) -> dict:
        c = self.client
        sc = {"mode": self.mode, "ckpt_step": c.sc_ckpt[0], "ckpt_seq": c.sc_ckpt[1], "state": c.sc_state,
              "seq": c.seq, "pending": c.pending, "applied_step": self.applied_step, "incarnation": c.incarnation,
              "update_stride": self.update_stride, "segment_index": self.segment_index,
              "lag_pending": self.lag_pending}
        tables = getattr(self.target, "tables", None)
        if tables:
            sc["tables"] = dict(tables)
        return {"sidecar": sc}

    def _checkpoint_arrays(self, state: dict, step: int) -> dict:
        """2026-11-27 C2 / C3 (openmm-ES docs/design_boundary_binary.md): the ndarrays of the MD tables (sidecar.tables)
        and anywhere in the Sidecar state's dict tree (sidecar.state: last_target, the method state, ...; not inside
        lists) leave the JSON: copied now (the writer may run in the background), stored in tables_<step>.npz as
        a0, a1, ...; the JSON keeps {"$npz": "a<k>"} and sidecar.tables_file. Lists stay in the JSON as before."""
        sc = state.get("sidecar")
        if not isinstance(sc, dict):
            return {}
        arrays = {}
        sc = dict(sc)
        if isinstance(sc.get("tables"), dict):
            sc["tables"] = _strip_arrays(sc["tables"], arrays)
        if isinstance(sc.get("state"), dict):
            sc["state"] = _strip_arrays(sc["state"], arrays)
        if not arrays:
            return {}
        sc["tables_file"] = tables_file(step)
        state["sidecar"] = sc
        return arrays

    def _run(self, total_steps: int) -> None:
        super()._run(total_steps)
        if self.client.pending and not self.ckpts_written and self.context.getStepCount() >= total_steps:
            # resumed at the last step with messages the Sidecar never checkpointed (e.g. it was gone, D4): the
            # replay happened in open(); a final joint checkpoint records it
            self._checkpoint(self.context.getStepCount())

    def run(self, total_steps: int) -> None:
        self._total = int(total_steps)
        ok = False
        try:
            self._run(total_steps)
            self._join_writer()   # the final checkpoint is on disk before the BYE
            ok = True
        finally:
            self.close()
            if self.client is not None:
                if ok:
                    self.client.bye()
                if self.process is not None:
                    self.process.stop() if ok else self.process.kill()
                self.client.close(2000 if ok else 0)  # let the BYE leave before the socket closes
                self.log(f"sidecar summary: waited {self.wait_total:.2f} s in total, {self.client.resyncs} resyncs, "
                         f"{self.client.relaunches} relaunches, gone={self.client.gone}")


_NPZ_KEY = "$npz"


def _strip_arrays(d: dict, arrays: dict) -> dict:
    """Copy of the dict tree d with each ndarray moved into `arrays` (as a copy) and {"$npz": key} left in place."""
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            key = f"a{len(arrays)}"
            arrays[key] = np.array(v, dtype=np.float64, copy=True)
            out[k] = {_NPZ_KEY: key}
        elif isinstance(v, dict):
            out[k] = _strip_arrays(v, arrays)
        else:
            out[k] = v
    return out


def _put_arrays(d: dict, npz) -> None:
    for k, v in d.items():
        if isinstance(v, dict):
            if set(v) == {_NPZ_KEY}:
                d[k] = npz[v[_NPZ_KEY]]
            else:
                _put_arrays(v, npz)


def _load_checkpoint_arrays(outdir: str, sc: dict) -> None:
    """In place: the placeholders in sidecar.tables and anywhere in sidecar.state -> the arrays of sc["tables_file"].
    state.json written before 2026-11-27 has no tables_file (its tables are JSON lists): nothing to do."""
    name = sc.get("tables_file")
    if name is None:
        return
    with np.load(os.path.join(outdir, name), allow_pickle=False) as z:
        npz = {k: z[k] for k in z.files}
    if isinstance(sc.get("tables"), dict):
        _put_arrays(sc["tables"], npz)
    if isinstance(sc.get("state"), dict):
        _put_arrays(sc["state"], npz)


def read_checkpoint_state(path: str) -> dict:
    """state.json (or state_<step>.json) of a Sidecar run with its arrays put back (tables_<step>.npz next to it,
    2026-11-27 C2 / C3). For tools that read the Sidecar state from a run directory (e.g. openmm-ES
    analysis/opes_dg.py): json.load alone gives {"$npz": "a<k>"} placeholders. Older files are returned as they are."""
    st = json.load(open(path))
    if isinstance(st.get("sidecar"), dict):
        _load_checkpoint_arrays(os.path.dirname(os.path.abspath(path)), st["sidecar"])
    return st
