"""Segment loop (extracted from openmm-ES `runtime/openmm_torchforce.py` SegmentRunner, 2026-11-18 snapshot,
see EXTRACTION.md; method code stripped per docs/RUNTIME_DESIGN.md §7.3 — the bias is replaced by the
Readout / CommitTarget / Identity / LocalSchedule interfaces, molink/runtime/interfaces.py).

Runs integrator.step(n) segments. At every boundary b (v0.3 §5.3 strict):
  1. reads the CVs (§5.5) and appends "step time_ps bias_version cv..." to colvar.dat, where bias_version is the
     parameter version that governed steps (b - n, b];
  2. applies scheduled parameter values for step b (LocalSchedule); if anything changed, commits it with
     set_parameters and increments the version (monotonic integer, no hashes, v0.3 §6.1); every version is appended
     to bias_versions.jsonl with its step and full parameter set;
  3. every `checkpoint_every` segments and at the end: Context checkpoint + state.json (atomic).
run(total_steps) is resumable: if outdir/state.json exists, the Context is restored from its checkpoint, colvar.dat
and bias_versions.jsonl are truncated to the checkpoint, and the run continues to total_steps. A fresh start also
writes identity.json (user sections from Identity + run/platform, decisions T7/T8); every resume verifies it field
by field and refuses on any semantic change (_check_identity).

OpenMM note: this loop drives an OpenMM Context (integrator.step / State / checkpoints, unit conversions via
openmm.unit). Framework-neutral driving is the host-integration step (KERNELCRAFT / adapters), not this module.
"""
from __future__ import annotations

import io
import json
import os
import threading
import time

import numpy as np
import openmm as mm
import openmm.unit as u

from .process import dump_config
from . import commit_checks
from .resume_files import verify, write_atomic
from .trajectory import DCDTrajectory


def _trajectory_spec(spec, segment_steps: int, n_particles: int) -> dict | None:
    """Validate run.trajectory: {every_steps, atoms, file}; None = no trajectory."""
    if spec is None:
        return None
    spec = dict(spec)
    unknown = sorted(set(spec) - {"every_steps", "atoms", "file"})
    if unknown:
        raise ValueError(f"trajectory: unknown keys {unknown}; allowed every_steps, atoms, file")
    every = spec.get("every_steps")
    if not isinstance(every, int) or isinstance(every, bool) or every < 1 or every % segment_steps:
        raise ValueError(f"trajectory.every_steps {every!r}: a positive multiple of segment_steps ({segment_steps}); "
                         "frames are written at segment boundaries")
    atoms = spec.get("atoms")
    if atoms is not None and atoms != "all":
        atoms = [int(i) for i in atoms]
        if not atoms or len(set(atoms)) != len(atoms) or min(atoms) < 0 or max(atoms) >= n_particles:
            raise ValueError(f"trajectory.atoms: distinct particle indices in [0, {n_particles})")
    else:
        atoms = None
    name = spec.get("file", "trajectory.dcd")
    if os.path.basename(name) != name or not name.endswith(".dcd"):
        raise ValueError(f"trajectory.file {name!r}: a file name ending in .dcd (written in the output directory)")
    return {"every_steps": every, "atoms": atoms, "file": name}


def _copy_tree(x):
    """dict 树的拷贝:ndarray 拷成 float64 / 原 dtype 的新数组,dict 递归,其余原样(local_tables,2026-12-15)。"""
    if isinstance(x, dict):
        return {k: _copy_tree(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return np.array(x)
    return x


def _strip_tree(x, arrays: dict):
    """dict 树里的 ndarray → {"$npz": "a<k>"},数组放进 arrays(同 SidecarRunner 的 tables_<step>.npz 约定)。"""
    if isinstance(x, dict):
        return {k: _strip_tree(v, arrays) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        key = f"a{len(arrays)}"
        arrays[key] = x
        return {"$npz": key}
    return x


def _put_tree(x, npz: dict):
    if isinstance(x, dict):
        if set(x) == {"$npz"}:
            return npz[x["$npz"]]
        return {k: _put_tree(v, npz) for k, v in x.items()}
    return x


def tables_file(step: int) -> str:
    """The tables of checkpoint `step` (2026-11-27 C2): written with checkpoint_<step>.chk, named in state.json."""
    return f"tables_{step}.npz"


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _named_diffs(path: str, old, new, out: list) -> None:
    """Field-by-field diff with named messages (identity.json has no hashes, project rule v0.3 §6.1):
    'CV phi.atoms: [8, 10, 14, 16] != [8, 10, 14, 17]'. Dicts recurse with dotted paths."""
    if isinstance(old, dict) and isinstance(new, dict):
        for k in sorted(set(old) | set(new), key=str):
            if k not in old:
                out.append(f"{path}.{k}: new in this run ({new[k]!r})")
            elif k not in new:
                out.append(f"{path}.{k}: removed in this run (was {old[k]!r})")
            else:
                _named_diffs(f"{path}.{k}", old[k], new[k], out)
        return
    if isinstance(old, list) and isinstance(new, list) and len(old) != len(new):
        out.append(f"{path}: {old!r} != {new!r}")
        return
    if old != new:
        out.append(f"{path}: {old!r} != {new!r}")


class SegmentRunner:
    """Runner kind recorded in identity.json (SidecarRunner overrides the class attribute)."""

    runner_kind = "segment"

    def __init__(self, context, target, readout, identity, segment_steps: int, outdir: str, *, run_id: str = "run",
                 checkpoint_every: int = 10, local_schedule=None, config=None, log=None, keep_checkpoints: int = 1,
                 resume_from: int | None = None, allow_platform_change: bool = False,
                 allow_legacy_resume: bool = False, trajectory: dict | None = None,
                 async_checkpoint: bool | None = None, local_tables=None, schedule=None):
        """target: CommitTarget (parameters / set_parameters / optional tables / set_table); readout: Readout
        (cv_names / cv_units / values_from_state, optional aux_from_state + aux_names / metric_from_state);
        identity: Identity (identity_sections() -> {"cvs": …, "biases": …}); local_schedule: optional
        LocalSchedule (path A: values(step) applied at every boundary).
        keep_checkpoints > 1: also keep state_<step>.json + checkpoint_<step>.chk of the last k checkpoints, and
        resume_from=<step> resumes from one of them instead of the newest (several walkers: the launcher resumes every
        walker from the newest checkpoint they all have).
        allow_platform_change / allow_legacy_resume: resume policy of the run-identity check (_check_identity,
        decisions T8/T10).
        trajectory: {every_steps, atoms (optional index list; default every particle), file (default
        trajectory.dcd)}: a DCD frame of the positions read at every boundary whose offset from the start step is a
        multiple of every_steps (a multiple of segment_steps), plus the start (contract §3, trajectory.py).
        async_checkpoint (default True, user 2026-11-06 C1): the Context checkpoint and state.json are taken at the
        checkpoint boundary as now, but written to disk by a background thread while the MD goes on; at most one write
        in flight, write errors raised at the next checkpoint / the end of run(). None = the default = True.
        config: optional; dumped to config.resolved.yaml on a fresh start (anything with a to_dict()).
        local_tables (2026-12-15): optional LocalTables (interfaces.py): tables updated in this process at every
        boundary (after the CV readout and the schedule), committed with target.set_table; the active tables and the
        method state go with every checkpoint (arrays in tables_<step>.npz) and are set again on resume. None = the
        runner as before (state.json and files unchanged).
        schedule (2026-12-16, PLAN_2026-12-03 底座 TODO P0.3): optional {report, update, save} (molink.runtime.events:
        each a period or a list of absolute Context steps; save is required). The run then advances from event to event
        instead of the segment grid: report = the colvar.dat row (+ trajectory frame on its grid), update = the
        local_schedule and local_tables commits, save = checkpoint; at one step always report -> update -> save; an
        end of run() off the save list writes an extra checkpoint marked "scheduled": false in state.json; every event
        goes to events.csv. segment_steps and checkpoint_every are then not used for timing (trajectory.every_steps
        must be a multiple of the report period). The normalised schedule is part of identity.json ("run.schedule"):
        a resume with another schedule is refused. SidecarRunner takes one too (2026-12-22, its _scheduled_events). A
        subclass that overrides _run does not (its loop would be bypassed). None = the segment grid as before.
        """
        if segment_steps < 1:
            raise ValueError("segment_steps must be >= 1")
        self.context, self.target, self.readout, self.identity = context, target, readout, identity
        self.n = int(segment_steps)
        self.integrator = context.getIntegrator()
        self.outdir, self.run_id, self.checkpoint_every = outdir, run_id, int(checkpoint_every)
        self.keep_checkpoints, self.resume_from = int(keep_checkpoints), resume_from
        self.async_checkpoint = True if async_checkpoint is None else bool(async_checkpoint)
        self._writer = None        # the background checkpoint writer (threading.Thread) in flight, if any
        self._writer_error = None
        self.allow_platform_change, self.allow_legacy_resume = bool(allow_platform_change), bool(allow_legacy_resume)
        self.config = config
        self.log = log or (lambda m: print(f"[{_now()}] {m}", flush=True))
        os.makedirs(outdir, exist_ok=True)
        self.p_state = os.path.join(outdir, "state.json")
        self.p_colvar = os.path.join(outdir, "colvar.dat")
        self.p_versions = os.path.join(outdir, "bias_versions.jsonl")
        self.version = 0
        self.start_step = None  # step of the fresh start; segment boundaries are start_step + k * n
        self._files = {}
        self.aux = readout if hasattr(readout, "aux_from_state") else None          # eabf: lambda, read with the CVs
        self.last_aux = []
        self.metric_source = readout if hasattr(readout, "metric_from_state") else None  # string: metric with the CVs
        self.last_metric = None
        self.local_schedule = local_schedule
        self.local_tables = local_tables
        self.last_cv = None        # CV values of the last readout (local_tables gets them)
        self.last_state = None     # the State of the last readout (trajectory frames reuse its positions)
        self.schedule = None
        if schedule is not None:
            from .events import EventSchedule
            if type(self)._run is not self._schedule_loop:
                raise ValueError(f"{type(self).__name__} runs its own loop and does not take a schedule "
                                 "(SegmentRunner does)")
            self.schedule = schedule if isinstance(schedule, EventSchedule) else EventSchedule(dict(schedule))
            if "save" not in self.schedule.names():
                raise ValueError("schedule needs 'save' (the resume points)")
        self.p_events = os.path.join(outdir, "events.csv") if self.schedule is not None else None
        rp = (self.schedule.periods.get("report") if self.schedule is not None else self.n) or 1
        self.traj_spec, self.traj = _trajectory_spec(trajectory, rp, context.getSystem().getNumParticles()), None

    @property
    def _schedule_loop(self):
        """The _run a schedule works with (SidecarRunner: its own)."""
        return SegmentRunner._run

    # ---- files (kept open during run(): re-opening per row costs ~20 ms on NFS)
    def _readout(self) -> tuple:
        """CV values (float64) and time (ps) at the current boundary (v0.3 §5.5)."""
        st = self.context.getState(getPositions=True)
        self.last_state = st
        self.last_aux = self.aux.aux_from_state(st) if self.aux is not None else []
        self.last_metric = self.metric_source.metric_from_state(st) if self.metric_source is not None else None
        self.last_cv = self.readout.values_from_state(st)
        return self.last_cv, st.getTime().value_in_unit(u.picosecond)

    @staticmethod
    def _format_row(step: int, t: float, version: int, s) -> str:
        return f"{step:d} {t:.6f} {version:d} " + " ".join(f"{v:.12e}" for v in s) + "\n"

    def _row(self, step: int, version: int) -> str:
        s, t = self._readout()
        return self._format_row(step, t, version, s)

    def _append(self, path: str, text: str) -> None:
        fh = self._files.get(path)
        if fh is None:
            fh = self._files[path] = open(path, "a")
        fh.write(text)
        fh.flush()

    def close(self) -> None:
        try:  # an exception path: the write in flight still finishes (its files are tmp + rename); report, do not raise
            self._join_writer()
        except RuntimeError as e:
            self.log(f"WARNING {e}")
        for fh in self._files.values():
            fh.close()
        self._files = {}
        if self.traj is not None:
            self.traj.close()
            self.traj = None

    # ---- trajectory (run.trajectory)
    def _traj_new(self, path: str) -> DCDTrajectory:
        sp = self.traj_spec
        periodic = self.context.getSystem().usesPeriodicBoundaryConditions()
        return DCDTrajectory(path, len(sp["atoms"]) if sp["atoms"] is not None else
                             self.context.getSystem().getNumParticles(), periodic, sp["every_steps"],
                             self.integrator.getStepSize().value_in_unit(u.picosecond))

    def _traj_start(self, step: int) -> None:
        if self.traj_spec is None:
            return
        self.traj = self._traj_new(os.path.join(self.outdir, self.traj_spec["file"]))
        self.traj.start(step)
        self._traj_frame(step)

    def _traj_resume(self, step: int) -> None:
        """Cut the file back to the frames at steps <= the checkpoint step, as colvar.dat. A file that is missing,
        written with another layout (atoms, every_steps) or short of frames before the checkpoint: continue in a new
        file <stem>_from<step>.dcd (no refusal)."""
        if self.traj_spec is None:
            return
        path = os.path.join(self.outdir, self.traj_spec["file"])
        every = self.traj_spec["every_steps"]
        first = self.start_step + ((step - self.start_step) // every + 1) * every  # first frame after the checkpoint
        self.traj = self._traj_new(path)
        if self.traj.resume(step) and self.traj.next_step() == first:
            return
        stem, ext = os.path.splitext(path)
        self.traj = self._traj_new(f"{stem}_from{step}{ext}")
        self.traj.start(first)
        self.log(f"trajectory: {path} missing or written with another layout; frames from step {first} go to "
                 f"{self.traj.path}")

    def _traj_frame(self, step: int) -> None:
        """Frame of the last readout if step is on the trajectory grid (call right after _readout at a boundary)."""
        if self.traj is None or (step - self.start_step) % self.traj_spec["every_steps"] != 0 \
                or step < self.traj.next_step():
            return
        st = self.last_state
        x = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        if self.traj_spec["atoms"] is not None:
            x = x[self.traj_spec["atoms"]]
        box = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer) if self.traj.periodic else None
        self.traj.write(step, x, box)

    def _truncate(self, step: int, version: int) -> None:
        if os.path.exists(self.p_colvar):
            keep = [l for l in open(self.p_colvar) if l.startswith("#") or int(l.split()[0]) <= step]
            open(self.p_colvar, "w").writelines(keep)
        if os.path.exists(self.p_versions):
            keep = [l for l in open(self.p_versions) if l.strip() and json.loads(l)["version"] <= version]
            open(self.p_versions, "w").writelines(keep)
        if self.p_events is not None and os.path.exists(self.p_events):  # events after the resume point did not happen
            keep = [l for l in open(self.p_events) if l.startswith("step,") or (l.strip() and int(l.split(",")[0]) <= step)]
            open(self.p_events, "w").writelines(keep)

    def _checkpoint(self, step: int, scheduled: bool = True) -> None:
        """Take the checkpoint at this boundary: the Context checkpoint bytes and state.json (serialised now, so later
        changes of the pending buffer, table, ... cannot reach it); write them to disk in the background (async, the
        default) or here. One write in flight at most, same files and order as before (tmp + rename, .chk before
        state.json, pruning last), a failed write is raised at the next join."""
        self._join_writer()   # invariant 1, and a failure of the previous write stops the run here
        name = f"checkpoint_{step}.chk"
        data = self.context.createCheckpoint()
        state = {"run_id": self.run_id, "step": step, "version": self.version, "segment_steps": self.n,
                 "start_step": self.start_step,
                 "parameters": self.target.parameters(self.context), "cv_names": self.readout.cv_names,
                 "checkpoint": name,
                 "written": _now(), **self._extra_state(), **({} if scheduled else {"scheduled": False})}
        arrays = self._checkpoint_arrays(state, step)  # tables out of the JSON (2026-11-27 C2): {key: float64 array}
        text = json.dumps(state)   # compact (user 2026-11-06 C2); readers use json.load
        if not self.async_checkpoint:
            self._write_checkpoint(step, name, data, text, arrays)
            return

        def job():
            try:
                self._write_checkpoint(step, name, data, text, arrays)
            except BaseException as e:  # noqa: BLE001 - kept and raised in the main thread (_join_writer)
                self._writer_error = (step, e)

        self._writer = threading.Thread(target=job, name=f"checkpoint-{step}", daemon=False)
        self._writer.start()

    def _join_writer(self) -> None:
        """Wait for the checkpoint write in flight; raise if it failed (the previous checkpoint on disk is intact)."""
        th, self._writer = self._writer, None
        if th is not None:
            th.join()
        err, self._writer_error = self._writer_error, None
        if err is not None:
            raise RuntimeError(f"writing checkpoint {err[0]} in the background failed: {err[1]!r}; the previous "
                               f"checkpoint in {self.outdir} is intact (resume from it)") from err[1]

    def _write_checkpoint(self, step: int, name: str, data: bytes, text: str, arrays: dict | None = None) -> None:
        """The disk half of _checkpoint (any thread): the order of the files is what resume relies on.
        2026-11-27 C2: the tables of this checkpoint (if any) go to tables_<step>.npz, after the .chk and before
        state.json (state.json, written last, is what makes the checkpoint; it names the .npz)."""
        # 2026-12-16 (P0.2): size + sha256 of the files this state.json names, checked on resume (resume_files)
        files = {"checkpoint": write_atomic(os.path.join(self.outdir, name), data)}
        if arrays:
            buf = io.BytesIO()
            np.savez(buf, **arrays)
            files["tables"] = write_atomic(os.path.join(self.outdir, tables_file(step)), buf.getvalue())
        st = json.loads(text)
        st["files"] = files
        text = json.dumps(st)
        with open(self.p_state + ".tmp", "w") as fh:
            fh.write(text)
        os.replace(self.p_state + ".tmp", self.p_state)
        if self.keep_checkpoints > 1:
            with open(os.path.join(self.outdir, f"state_{step}.json.tmp"), "w") as fh:
                fh.write(text)
            os.replace(os.path.join(self.outdir, f"state_{step}.json.tmp"), os.path.join(self.outdir, f"state_{step}.json"))
        listing = set(os.listdir(self.outdir))
        kept = sorted((int(f[11:-4]) for f in listing if f.startswith("checkpoint_") and f.endswith(".chk")
                       and f[11:-4].isdigit()), reverse=True)
        valid = [k for k in kept if k <= step]  # newer ones belong to a timeline abandoned by resume_from
        for old in kept:  # checkpoints written by this runner, beyond the newest keep_checkpoints (always keep `step`)
            if old != step and (old > step or valid.index(old) >= self.keep_checkpoints):
                for f in (f"checkpoint_{old}.chk", f"state_{old}.json", tables_file(old)):
                    # membership in the listing instead of os.path.exists: a stat right after the removal cost
                    # ~0.65 s on the project NFS (2026-11-05)
                    if f in listing:
                        os.remove(os.path.join(self.outdir, f))

    def _extra_state(self) -> dict:
        if self.local_tables is None:
            return {}
        # copies now: the writer may run in the background while the method / target change the arrays
        return {"local": {"tables": {k: np.array(v, dtype=np.float64) for k, v in self.target.tables.items()},
                          "method": _copy_tree(self.local_tables.state())}}

    def _checkpoint_arrays(self, state: dict, step: int) -> dict:
        """Hook (2026-11-27 C2): take the arrays out of `state` (in place, placeholders instead) and return them;
        _write_checkpoint stores them in tables_<step>.npz. Default: none (state.json as before); with local_tables
        (2026-12-15) the ndarrays of state["local"] (as SidecarRunner does for its "sidecar" block)."""
        loc = state.get("local")
        if not isinstance(loc, dict):
            return {}
        arrays = {}
        state["local"] = _strip_tree(loc, arrays)
        if arrays:
            state["local"]["tables_file"] = tables_file(step)
        return arrays

    def _restore_local(self, st: dict, apply: bool) -> None:
        """local_tables (2026-12-15): read state["local"] (with tables_<step>.npz); apply = set the tables and load the
        method state, else only check that it reads."""
        if self.local_tables is None:
            return
        loc = st.get("local")
        if not isinstance(loc, dict):
            raise ValueError("this run has local_tables but the checkpoint has no 'local' block")
        loc = _copy_tree(loc)
        name = loc.pop("tables_file", None)
        if name is not None:
            with np.load(os.path.join(self.outdir, name), allow_pickle=False) as z:
                npz = {k: z[k] for k in z.files}
            loc = _put_tree(loc, npz)
        if apply:
            for tname, values in loc["tables"].items():
                self.target.set_table(self.context, tname, values)
            self.local_tables.load(loc["method"])

    def _commit_local_tables(self, step: int) -> None:
        if self.local_tables is None:
            return
        new = self.local_tables.tables(step, self.last_cv)
        if not new:
            return
        for tname, values in new.items():
            self.target.set_table(self.context, tname, values)
        self.version += 1
        rec = {"version": self.version, "step": step, "parameters": self.target.parameters(self.context),
               "tables": {k: {"n": int(np.size(v))} for k, v in new.items()}}
        self._append(self.p_versions, json.dumps(rec) + "\n")

    # ---- run identity (user sections + run/platform; field-by-field, no hashes)
    def _platform_identity(self) -> dict:
        plat = self.context.getPlatform()
        try:
            precision = plat.getPropertyValue(self.context, "Precision")
        except Exception:  # Reference / CPU have no precision property
            precision = None
        out = {"name": plat.getName(), "precision": precision}
        backend = getattr(self.target, "force_backend", "torch")
        if backend != "torch":   # recorded only when not the default, so the identity.json of TorchForce runs is
            out["force_backend"] = backend   # unchanged; a switch refuses like a platform change (MOLINK leg)
        return out

    def _identity(self) -> dict:
        sections = self.identity.identity_sections()
        return {**sections,
                "run": {"segment_steps": self.n, "update_stride": getattr(self, "update_stride", 1),
                        "walkers": getattr(self, "n_walkers", 1),
                        "runner": self.runner_kind,
                        "mode": getattr(self, "mode", None),
                        **({"schedule": self.schedule.spec()} if self.schedule is not None else {})},
                "platform": self._platform_identity()}

    def _write_identity(self) -> None:
        p = os.path.join(self.outdir, "identity.json")
        with open(p + ".tmp", "w") as fh:
            json.dump(self._identity(), fh, indent=1, sort_keys=True)
        os.replace(p + ".tmp", p)

    def _check_identity(self) -> None:
        """Resume policy (T7/T8/T10). A fresh run wrote identity.json next to state.json; a resume compares the
        user sections field by field against this run: any changed field, the segment grid, mode or walker count
        changed -> refuse with a named diff. A platform/precision change refuses by default;
        allow_platform_change=True lets it through with a warning (the bitwise guarantees are gone then). An output
        without identity.json (written by an older version) resumes only with allow_legacy_resume=True, unchecked,
        as before."""
        p = os.path.join(self.outdir, "identity.json")
        if not os.path.exists(p):
            if not self.allow_legacy_resume:
                raise ValueError(f"{p} does not exist: this output predates the run-identity check, so its CV/bias "
                                 "semantics cannot be verified; to resume anyway (unchecked, as before) pass "
                                 "allow_legacy_resume=True")
            self.log("WARNING: resuming without an identity check (allow_legacy_resume=True): the output predates "
                     "identity.json")
            return
        old = json.load(open(p))
        new = self._identity()
        labels = {"cvs": "CV", "biases": "bias"}
        diffs, platform_diffs = [], []
        for section in new:
            # user sections only (Identity.identity_sections(): cvs / biases …); run and platform are compared
            # below, platform with its own allow_platform_change policy (T10)
            if section in ("run", "platform") or not isinstance(new[section], dict):
                continue
            label = labels.get(section, section)
            o_sec = old.get(section, {})
            for name in sorted(set(o_sec) | set(new[section])):
                if name not in o_sec:
                    diffs.append(f"{label} {name}: not in the recorded identity (new in this run)")
                elif name not in new[section]:
                    diffs.append(f"{label} {name}: no longer in this run")
                else:
                    _named_diffs(f"{label} {name}", o_sec[name], new[section][name], diffs)
        _named_diffs("run", old.get("run", {}), new["run"], diffs)
        if old.get("platform") is not None:
            _named_diffs("platform", old["platform"], new["platform"], platform_diffs)
        if platform_diffs:
            if self.allow_platform_change:
                self.log("WARNING: " + "; ".join(platform_diffs) + ": bitwise resume guarantees are gone for this "
                         "continuation (allow_platform_change=True)")
            else:
                raise ValueError(f"{self.p_state}: refusing to resume, the platform/precision changed "
                                 f"({'; '.join(platform_diffs)}); pass allow_platform_change=True to continue "
                                 "without the bitwise guarantees")
        if diffs:
            raise ValueError(f"{self.p_state}: refusing to resume, the run identity changed:\n  "
                             + "\n  ".join(diffs))

    # ---- commits
    def _commit_schedule(self, step: int) -> None:
        if self.local_schedule is None:
            return
        values = self.local_schedule.values(step)
        if not values:
            return
        current = self.target.parameters(self.context)
        changed = {g: v for g, v in values.items() if current[g] != v}
        if changed:
            self.target.set_parameters(self.context, changed)
            self.version += 1
            rec = {"version": self.version, "step": step, "parameters": self.target.parameters(self.context)}
            self._append(self.p_versions, json.dumps(rec) + "\n")

    def commit(self, values: dict) -> int:
        """Manual commit between segments (e.g. from a driver script); returns the new version."""
        self.target.set_parameters(self.context, values)
        self.version += 1
        step = self.context.getStepCount()
        with open(self.p_versions, "a") as fh:  # outside run(): no cached handle
            fh.write(json.dumps({"version": self.version, "step": step,
                                 "parameters": self.target.parameters(self.context)}) + "\n")
        return self.version

    # ---- main loop
    def _start(self) -> int:
        if os.path.exists(self.p_state):
            st = json.load(open(self.p_state))
            if self.resume_from is not None and st["step"] != self.resume_from:
                p = os.path.join(self.outdir, f"state_{self.resume_from}.json")
                if not os.path.exists(p):
                    raise FileNotFoundError(f"resume_from={self.resume_from}: {p} does not exist (newest is {st['step']})")
                newest = st["step"]
                st = json.load(open(p))
                # 2026-12-07 (PLAN_2026-12-03 §1, docs/archive/handoffs/HANDOFF_2026-11-30.md): check the older checkpoint before touching
                # anything. Before, the newer checkpoints were removed and state.json replaced first, so a missing or
                # broken .chk / tables_<step>.npz of the older one raised with the newer resume point already gone.
                try:
                    self._validate_resume(st)
                except Exception as e:
                    raise RuntimeError(f"resume_from={self.resume_from}: checkpoint {self.resume_from} cannot be resumed "
                                       f"({e!r}); nothing was changed: {self.p_state} (step {newest}), the newer "
                                       "checkpoints and the outputs are as they were") from e
                self.log(f"resuming from the older checkpoint {self.resume_from} (newest {newest}); the newer "
                         "checkpoints belong to an abandoned timeline and are removed now")
                # state.json first: a crash before the removal below leaves newer files that state.json does not name;
                # the pruning in _write_checkpoint removes anything newer than the checkpoint it writes
                with open(self.p_state + ".tmp", "w") as fh:
                    json.dump(st, fh)
                os.replace(self.p_state + ".tmp", self.p_state)
                for f in os.listdir(self.outdir):  # review P1-4: never leave them for a later crash to resume from
                    for pre, suf in (("checkpoint_", ".chk"), ("state_", ".json"), ("tables_", ".npz")):
                        if f.startswith(pre) and f.endswith(suf) and f[len(pre):-len(suf)].isdigit() \
                                and int(f[len(pre):-len(suf)]) > self.resume_from:
                            os.remove(os.path.join(self.outdir, f))
            return self._resume(st)
        step = self._fresh(self.context.getStepCount())
        self._write_identity()
        return step

    def _verify_files(self, st: dict) -> bytes:
        """2026-12-16 (P0.2): the checkpoint (and tables_<step>.npz) state.json names, against the size / sha256 it
        recorded (state.json written before 2026-12-16: existence only). Returns the checkpoint bytes."""
        rec = st.get("files") or {}
        data = verify(os.path.join(self.outdir, st["checkpoint"]), rec.get("checkpoint"), "checkpoint")
        named = [b.get("tables_file") for b in (st.get("local"), st.get("sidecar")) if isinstance(b, dict)]
        named = [n for n in named if n]
        if rec.get("tables") or named:
            verify(os.path.join(self.outdir, named[0] if named else tables_file(st["step"])), rec.get("tables"),
                   "checkpoint arrays")
        return data

    def _validate_resume(self, st: dict) -> None:
        """Checks of a checkpoint before resume_from switches the timeline to it (2026-12-07): the run identity, the CV
        columns, the OpenMM checkpoint loads and has the step of st. No file is changed (the Context is loaded; _resume
        loads it again). Subclasses add their own parts (SidecarRunner: the tables_<step>.npz arrays)."""
        self._check_identity()
        if st["cv_names"] != self.readout.cv_names:
            raise ValueError(f"CV columns {st['cv_names']} differ from this run's {self.readout.cv_names}")
        self.context.loadCheckpoint(self._verify_files(st))
        if self.context.getStepCount() != st["step"]:
            raise RuntimeError(f"checkpoint step {self.context.getStepCount()} != state step {st['step']}")
        self._restore_local(st, apply=False)

    def _resume(self, st: dict) -> int:
        self._check_identity()
        if st["cv_names"] != self.readout.cv_names:
            raise ValueError(f"{self.p_state}: CV columns {st['cv_names']} differ from this run's {self.readout.cv_names}")
        self.context.loadCheckpoint(self._verify_files(st))
        if self.context.getStepCount() != st["step"]:
            raise RuntimeError(f"checkpoint step {self.context.getStepCount()} != state.json step {st['step']}")
        current = self.target.parameters(self.context)
        diff = {g: v for g, v in st["parameters"].items() if current.get(g) != v}
        if diff:  # checkpoints carry parameters; only touch them if they disagree
            self.target.set_parameters(self.context, diff)
        self._restore_local(st, apply=True)  # 2026-12-15: tables are not in the OpenMM checkpoint
        self.version, self.run_id = st["version"], st["run_id"]
        self.start_step = st.get("start_step", 0)
        self._truncate(st["step"], st["version"])
        self._traj_resume(st["step"])
        self.log(f"resumed run {self.run_id} at step {st['step']} (bias version {self.version}) from {st['checkpoint']}")
        return st["step"]

    def _fresh(self, step: int) -> int:
        self.start_step = step
        if self.config is not None:
            dump_config(self.config, os.path.join(self.outdir, "config.resolved.yaml"))
        with open(self.p_colvar, "w") as fh:
            fh.write("#! FIELDS step time_ps bias_version " + " ".join(self.readout.cv_names) + "\n")
        if self.p_events is not None:
            with open(self.p_events, "w") as fh:
                fh.write("step,event,note\n")
        if self.local_schedule is not None:
            sched = self.local_schedule.values(step)  # schedule value at the first step is part of version 0
            if sched:
                self.target.set_parameters(self.context, sched)
        self.version = 0
        with open(self.p_versions, "w") as fh:
            fh.write(json.dumps({"version": 0, "step": step, "parameters": self.target.parameters(self.context)}) + "\n")
        self._append(self.p_colvar, self._row(step, self.version))
        self._traj_start(step)
        self.log(f"start run {self.run_id} at step {step}, segment {self.n} steps, params {self.target.parameters(self.context)}")
        return step

    def _boundary(self, step: int) -> None:
        self._append(self.p_colvar, self._row(step, self.version))  # version that governed (step - n, step]
        self._traj_frame(step)
        self._commit_schedule(step)
        self._commit_local_tables(step)

    def run(self, total_steps: int) -> None:
        try:
            self._run(total_steps)
            self._join_writer()   # run() returns = the final checkpoint is on disk (as before)
            self._write_timings()
        finally:
            self.close()

    def _write_timings(self) -> None:
        """timings.json: GPU time of every module, only when a MOLINKForce was built with profiling on (2026-12-22)."""
        from molink.forces import timings
        t = timings.collect(self.context)
        if t:
            from .resume_files import write_atomic
            write_atomic(os.path.join(self.outdir, "timings.json"),
                         json.dumps({"step": self.context.getStepCount(), "forces": t}, indent=1).encode())
            self.log(timings.text(t))

    def _advance(self, n: int) -> None:
        self.integrator.step(n)

    def _run(self, total_steps: int) -> None:
        if self.schedule is not None:
            return self._run_scheduled(total_steps)
        step = self._start()
        t0, s0, seg = time.time(), step, 0
        while step < total_steps:
            # segments stay on the grid start_step + k * n: a short last segment (total not on the grid) is completed
            # by the next run() (review P1-1: otherwise later boundaries, e.g. a PACE, shift for good)
            n = min(self.n - (step - self.start_step) % self.n, total_steps - step)
            self._advance(n)
            step += n
            seg += 1
            if self.context.getStepCount() != step:
                raise RuntimeError(f"step count {self.context.getStepCount()} != expected {step}")
            if not hasattr(self, "_check_scopes"):  # 2026-12-16 (P1.1): only this Context's module checks
                self._check_scopes = commit_checks.scopes_of(self.context)
            commit_checks.run(self._check_scopes)  # 2026-12-08: modules that detect errors asynchronously (jax_mlp edge overflow)
            self._boundary(step)
            if seg % self.checkpoint_every == 0 or step >= total_steps:
                self._checkpoint(step)
                rate = (step - s0) / max(time.time() - t0, 1e-9)
                self.log(f"step {step}/{total_steps}  version {self.version}  {rate:.0f} steps/s")
        if step == s0 and not os.path.exists(self.p_state):
            self._checkpoint(step)

    def _scheduled_events(self, step: int, evs: list) -> None:
        """The report and update events of one step (save is the caller's)."""
        if "report" in evs:
            self._append(self.p_colvar, self._row(step, self.version))  # version that governed up to this step
            self._traj_frame(step)
            self._append(self.p_events, f"{step},report,\n")
        if "update" in evs:
            if "report" not in evs:
                self._readout()   # local_tables gets the CV values at this step
            self._commit_schedule(step)
            self._commit_local_tables(step)
            self._append(self.p_events, f"{step},update,\n")

    def _run_scheduled(self, total_steps: int) -> None:
        """schedule given (2026-12-16, P0.3): advance to the next event step (absolute Context steps, the same on a
        resume), run its events in the order report -> update -> save; the end of this call off the save list saves
        too (unscheduled)."""
        step = self._start()
        t0, s0 = time.time(), step
        scopes = commit_checks.scopes_of(self.context)
        while step < total_steps:
            nxt = self.schedule.next_after(step)
            target = total_steps if nxt is None else min(nxt, total_steps)
            self._advance(target - step)
            step = target
            if self.context.getStepCount() != step:
                raise RuntimeError(f"step count {self.context.getStepCount()} != expected {step}")
            commit_checks.run(scopes)
            evs = self.schedule.events_at(step)
            self._scheduled_events(step, evs)
            if "save" in evs or step >= total_steps:
                self._checkpoint(step, scheduled="save" in evs)
                self._append(self.p_events, f"{step},save,{'' if 'save' in evs else 'unscheduled(end)'}\n")
                rate = (step - s0) / max(time.time() - t0, 1e-9)
                self.log(f"step {step}/{total_steps}  version {self.version}  {rate:.0f} steps/s")
        if step == s0 and not os.path.exists(self.p_state):
            self._checkpoint(step)
