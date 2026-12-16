"""`molink` CLI (proposed surface from ARCH §9.2, v0 subset).

Working today (no GPU needed unless a driver says otherwise):
  molink module inspect <dir|manifest>
  molink module install <dir> [--arch sm_89] [--no-validate]
  molink module list
  molink build --modules m1.yaml,m2.yaml [--profile-json p.json] [--out DIR]
  molink plan validate <plan.json> [--graph graph.json]
  molink plan replay <plan.json>
  molink plan plugin <tasks.json> --out DIR   (M4: MOLINKForce backend tasks)
  molink cache list
  molink cache invalidate <name|key>
  molink run --manifest M [--instance I] --total-steps N --driver module:func [--out DIR]
      unified job entry (phase 1): v0.1/v0.2 validation + periodic_update (segment loop, in_process or
      sidecar) + observer (attached to a driver Simulation) + force_provider with adapter openmm_force
      (molink.forces.attach into the driver's System; checkpoint + energies.csv, resumable). force_provider
      with native_c_abi still goes through build/plan.

Stub:
  molink benchmark ...   -> bench/run.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import __version__
from .ir import Graph, combine, from_manifest
from .legality import check as legality_check
from .scheduler import ExecutionPlan, make_plan, replay, select_variants, validate_plan


def _manifest_path(arg: str) -> str:
    """Accept either a manifest file or a module directory."""
    if os.path.isfile(arg):
        return arg
    if os.path.isdir(arg):
        for cand in ("manifest.yaml", "manifest.yml", "manifest.json"):
            p = os.path.join(arg, cand)
            if os.path.exists(p):
                return p
    raise FileNotFoundError(f"no manifest found at {arg}")


def _load_with_validation(path: str):
    from .manifest import load_manifest, validate_manifest
    m = load_manifest(path)
    res = validate_manifest(m, subject=path)
    return m, res


# ---------------------------------------------------------------- module ----

def cmd_module_inspect(args) -> int:
    path = _manifest_path(args.path)
    m, res = _load_with_validation(path)
    print(f"# {path}")
    print(f"  name={m.get('name')} version={m.get('version')} abi={m.get('abi_version')} kind={m.get('kind')}")
    print(f"  stages: {[st.get('id') for st in m.get('stages', [])]}")
    print(f"  variants: {[v.get('id') for v in m.get('variants', [])]}")
    print(res.summary())
    return 0 if res.ok else 1


def cmd_module_install(args) -> int:
    from . import cache as cache_mod
    path = _manifest_path(args.path)
    module_dir = os.path.dirname(path) or "."
    try:
        entry = cache_mod.install(module_dir, arch=args.arch, validate=not args.no_validate)
    except (FileNotFoundError, ValueError) as exc:
        print(f"install failed: {exc}", file=sys.stderr)
        return 1
    print(f"installed {entry['name']} {entry['version']} -> {entry['key'][:12]} ({entry['path']})")
    return 0


def cmd_module_list(args) -> int:
    from . import cache as cache_mod
    entries = cache_mod.list_entries()
    if not entries:
        print("(cache empty)")
        return 0
    for e in entries:
        print(f"{e['key'][:12]}  {e['name']:<20s} {str(e['version']):<10s} abi={e['abi_version']} arch={e.get('arch') or '-'}")
    return 0


# ----------------------------------------------------------------- build ----

def cmd_build(args) -> int:
    manifests = {}
    graphs = []
    failed = False
    for spec in [s.strip() for s in args.modules.split(",") if s.strip()]:
        path = _manifest_path(spec)
        m, res = _load_with_validation(path)
        print(res.summary())
        if not res.ok:
            failed = True
            continue
        manifests[m["name"]] = m
        graphs.append(from_manifest(m))

    costs = {}
    if args.profile_json:
        with open(args.profile_json, "r", encoding="utf-8") as fh:
            costs = json.load(fh)  # {task_id: {variant_id: seconds}}

    if failed:
        print("build aborted: invalid manifest(s)", file=sys.stderr)
        return 1
    if not graphs:
        print("no modules to build", file=sys.stderr)
        return 1

    try:
        g = combine(graphs, force_merge=not args.no_force_merge)
    except ValueError as exc:
        # e.g. shared buffers declared incompatibly across modules
        print(f"build failed: {exc}", file=sys.stderr)
        return 1
    rep = legality_check(g, manifests)
    print(rep.summary())
    # Contract: any legality error exits nonzero and no plan is written;
    # warnings and opaque demotions proceed and are printed above.
    if not rep.ok:
        print("build aborted: legality errors (no plan written)", file=sys.stderr)
        return 1

    plan_graph = rep.graph if rep.graph is not None else g
    variants = select_variants(plan_graph, costs)
    try:
        plan = make_plan(plan_graph, costs=costs, variants=variants,
                         n_streams=1 if args.single_stream else 2)
    except Exception as exc:
        print(f"scheduling failed: {exc}", file=sys.stderr)
        return 1

    issues = validate_plan(plan, plan_graph)
    if issues:
        for i in issues:
            print(f"PLAN VIOLATION: {i}", file=sys.stderr)
        return 1

    os.makedirs(args.out, exist_ok=True)
    graph_path = os.path.join(args.out, "graph.json")
    plan_path = os.path.join(args.out, "plan.json")
    with open(graph_path, "w", encoding="utf-8") as fh:
        json.dump(plan_graph.to_json(), fh, indent=2)
    with open(plan_path, "w", encoding="utf-8") as fh:
        json.dump(plan.to_json(), fh, indent=2)

    n_tasks = len(plan_graph.tasks)
    streams = ", ".join(f"s{sid}:{len(ts)}" for sid, ts in sorted(plan.streams.items()))
    print(f"build OK: {n_tasks} tasks, streams [{streams}], {len(plan.events)} event(s)")
    print(f"  variants: {plan.variants}")
    if rep.demoted_to_opaque:
        print(f"  opaque modules: {rep.demoted_to_opaque}")
    print(f"  wrote {graph_path}\n  wrote {plan_path}")
    return 0


# ------------------------------------------------------------------ plan ----

def cmd_plan_validate(args) -> int:
    with open(args.plan, "r", encoding="utf-8") as fh:
        plan = ExecutionPlan.from_json(json.load(fh))
    graph_path = args.graph or os.path.join(os.path.dirname(args.plan) or ".", "graph.json")
    with open(graph_path, "r", encoding="utf-8") as fh:
        g = Graph.from_json(json.load(fh))
    issues = validate_plan(plan, g)
    if issues:
        for i in issues:
            print(f"VIOLATION: {i}", file=sys.stderr)
        return 1
    print(f"plan valid: {len(g.tasks)} tasks, {len(plan.events)} event(s)")
    return 0


def cmd_plan_plugin(args) -> int:
    """M4 (docs/MERGE_KOKKOS_PLAN.md §3.3): plan the internal tasks of one
    MOLINKForce backend. Input is the IR JSON exported by the plugin's
    `molink_backend_tasks <backend>` (tasks + read/write sets, no edges).
    Single stream only: the plugin runs every task on its one Kokkos stream.
    Writes graph.json (augmented), plan.json and order.txt (one task id per
    line, consumed by MOLINKForce::setExecutionOrder)."""
    with open(args.graph, "r", encoding="utf-8") as fh:
        g = Graph.from_json(json.load(fh))
    t0 = time.perf_counter()
    rep = legality_check(g, {})
    t1 = time.perf_counter()
    print(rep.summary())
    if not rep.ok:
        print("plan aborted: legality errors (no plan written)", file=sys.stderr)
        return 1
    plan_graph = rep.graph
    try:
        plan = make_plan(plan_graph, n_streams=1)
    except Exception as exc:
        print(f"scheduling failed: {exc}", file=sys.stderr)
        return 1
    t2 = time.perf_counter()
    issues = validate_plan(plan, plan_graph)
    if issues:
        for i in issues:
            print(f"PLAN VIOLATION: {i}", file=sys.stderr)
        return 1
    order = plan.streams.get(0, [])

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "graph.json"), "w", encoding="utf-8") as fh:
        json.dump(plan_graph.to_json(), fh, indent=2)
    with open(os.path.join(args.out, "plan.json"), "w", encoding="utf-8") as fh:
        json.dump(plan.to_json(), fh, indent=2)
    with open(os.path.join(args.out, "order.txt"), "w", encoding="utf-8") as fh:
        fh.write("".join(f"{tid}\n" for tid in order))
    print(f"plan OK: {len(order)} task(s) on 1 stream: {' -> '.join(order)}")
    print(f"  scheduler time: legality {1e3 * (t1 - t0):.3f} ms, make_plan {1e3 * (t2 - t1):.3f} ms")
    print(f"  wrote {os.path.join(args.out, 'order.txt')}")
    return 0


def cmd_plan_replay(args) -> int:
    with open(args.plan, "r", encoding="utf-8") as fh:
        plan = ExecutionPlan.from_json(json.load(fh))
    ops = replay(plan)
    for op in ops:
        if op[0] == "wait":
            print(f"  wait  {op[1]}")
        else:
            print(f"  launch {op[1]:<28s} on {op[2]}")
    print(f"replay OK: {sum(1 for o in ops if o[0] == 'launch')} launch(es), "
          f"{sum(1 for o in ops if o[0] == 'wait')} wait(s) — dry run, no device work")
    return 0


# ----------------------------------------------------------------- cache ----

def cmd_cache_list(args) -> int:
    return cmd_module_list(args)


def cmd_cache_invalidate(args) -> int:
    from . import cache as cache_mod
    n = cache_mod.invalidate(args.name_or_key)
    print(f"invalidated {n} entr(y|ies) matching {args.name_or_key!r}")
    return 0


# ------------------------------------------------------------ stubs ---------

def cmd_benchmark(args) -> int:
    print("benchmark needs OpenMM + GPU: use bench/run.py on a compute node", file=sys.stderr)
    print("  python bench/run.py --workload <dir> --variant M|A|B --steps N", file=sys.stderr)
    return 2


# ---------------------------------------------------------------- run -------

def _load_driver(spec: str):
    module, sep, attr = spec.partition(":")
    if not sep or not module or not attr:
        raise ValueError(f'--driver {spec!r} must be "module:func"')
    import importlib
    return getattr(importlib.import_module(module), attr)


def _run_periodic(m: dict, instance: dict, args) -> int:
    from .runtime.demo import build_periodic_bundle  # noqa: F401 (only used via --driver)
    if not args.driver:
        print("`molink run` periodic_update needs --driver module:func (phase-1 demo seam; real MD drivers "
              "arrive with host integration, docs/RUNTIME_DESIGN.md §2.2)", file=sys.stderr)
        return 2
    if not args.total_steps or args.total_steps < 1:
        print("`molink run` needs --total-steps >= 1", file=sys.stderr)
        return 2
    try:
        entry = _load_driver(args.driver)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    try:
        bundle = entry(m, instance)
    except Exception as e:  # noqa: BLE001 - driver errors are the run's error; report and fail
        print(f"driver {args.driver!r} failed: {e!r}", file=sys.stderr)
        return 1
    timing = m["timing"]
    outdir = args.out or "molink_run"
    mode = {"strict": "strict", "async_lagged": "async"}[timing["mode"]]
    common = dict(run_id=m["name"], log=print)
    if os.path.isfile(os.path.join(outdir, "state.json")):
        print(f"resuming from {outdir}/state.json (a run always continues from the last checkpoint)")
    sidecar = m.get("process", {}).get("model") == "sidecar"
    update_stride = int(timing.get("update_stride", 1))
    try:
        if sidecar:
            from .runtime.sidecar_runner import SidecarRunner
            spec = bundle.get("spec")
            if spec is None:
                print("sidecar runs need a MethodSpec in the driver bundle", file=sys.stderr)
                return 2
            if mode not in spec.modes:  # MethodSpec.modes use the runner's names (strict / async), not the manifest's
                print(f"manifest mode {timing['mode']!r} (runner mode {mode!r}) not in the method spec modes "
                      f"{tuple(spec.modes)}", file=sys.stderr)
                return 2
            segment_steps = int(bundle.get("segment_steps", timing["segment_steps"]))
            if segment_steps != int(timing["segment_steps"]):
                print(f"driver segment_steps {segment_steps} != manifest timing.segment_steps "
                      f"{timing['segment_steps']}", file=sys.stderr)
                return 2
            cfg_opts = getattr(bundle.get("config"), "extra", {}).get("sidecar", {})
            if int(cfg_opts.get("update_stride", 1)) != update_stride:
                print(f"manifest timing.update_stride {update_stride} != driver config sidecar.update_stride "
                      f"{cfg_opts.get('update_stride', 1)} (the Sidecar checks it at HELLO)", file=sys.stderr)
                return 2
            runner = SidecarRunner(bundle["context"], bundle["target"], bundle["readout"], bundle["identity"],
                                   segment_steps, outdir, spec=spec, config=bundle["config"],
                                   mode=mode, **common)
        else:
            from .runtime.segment import SegmentRunner
            if update_stride != 1:
                # the extracted SegmentRunner applies the local schedule at every boundary (openmm-ES path A);
                # stride > 1 is the Sidecar path's update-boundary counting
                print("in_process periodic_update runs with update_stride 1 (the schedule applies at every "
                      "boundary); stride > 1 is the sidecar path", file=sys.stderr)
                return 2
            runner = SegmentRunner(bundle["context"], bundle["target"], bundle["readout"], bundle["identity"],
                                   int(timing["segment_steps"]), outdir, local_schedule=bundle.get("local_schedule"),
                                   config=bundle.get("config"), **common)
        runner.run(int(args.total_steps))
        print(f"done: {outdir}/state.json at step "
              f"{json.load(open(os.path.join(outdir, 'state.json')))['step']}, bias version {runner.version}")
        return 0
    except Exception as e:  # noqa: BLE001 - run errors: report, keep the checkpoint for resume
        print(f"run failed: {e!r} (the last checkpoint in {outdir} is intact; rerun the same command to resume)",
              file=sys.stderr)
        return 1


def _run_observer(m: dict, instance: dict, args) -> int:
    if not args.driver:
        print("`molink run` observer needs --driver module:func returning an openmm.app.Simulation (phase-1 demo "
              "seam; the MD-attached driver arrives with host integration)", file=sys.stderr)
        return 2
    if not args.total_steps or args.total_steps < 1:
        print("`molink run` needs --total-steps >= 1", file=sys.stderr)
        return 2
    try:
        build = _load_driver(args.driver)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    # HamiltonianIR 准入核对(可选:实例写了 admission 块才查;ADR-007,施工计划 H1-5)
    from .observer.admission import AdmissionRefused, check_admission
    try:
        admission = check_admission(instance)
    except AdmissionRefused as e:
        print(f"refused by the plugin registry: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - bad admission config / unreadable files
        print(f"admission check failed: {e!r}", file=sys.stderr)
        return 2
    if admission["status"] == "not_admitted":
        print("NOTE: observer runs without HamiltonianIR admission (no admission block in the instance)")
    for w in admission.get("warnings", ()):
        print(f"WARNING admission: {w} (recorded-class change; run continues)")
    try:
        simulation = build(m, instance)
    except Exception as e:  # noqa: BLE001
        print(f"driver {args.driver!r} failed: {e!r}", file=sys.stderr)
        return 1
    from .observer.reporter import ObserverReporter
    path = instance.get("outputs", {}).get("records", {}).get("path")
    reporter = ObserverReporter(m, instance=instance, admission=admission)
    simulation.reporters.append(reporter)
    try:
        simulation.step(int(args.total_steps))
        import time
        records, deadline = [], time.time() + 60.0
        while reporter.pending > 0 and time.time() < deadline:  # drain: the sidecar worker computes asynchronously
            records.extend(reporter.poll())
            time.sleep(0.05)
        records.extend(reporter.poll())
        reporter.close()
    except Exception as e:  # noqa: BLE001
        print(f"run failed: {e!r}", file=sys.stderr)
        return 1
    print(f"done: {len(records)} record(s) polled ({reporter.n_submitted} frame(s) submitted), output {path!r} "
          "(per-record flush by the parent process)")
    return 0


def _first_evaluation(context, outdir) -> bool:
    """一次能量 + 力求值(2026-12-16,P1.4):模块在第一次评估就出错时(旧构建不认计划里的算子、容量溢出、设备错误……)
    在改写任何输出之前给出诊断。"""
    try:
        context.getState(getEnergy=True, getForces=True)
    except Exception as e:  # noqa: BLE001
        print(f"the first force evaluation failed: {e!r}; nothing was written to {outdir} (check the module build: "
              f"run.json of a good run records the loaded libraries)", file=sys.stderr)
        return False
    return True


class _ResumeError(Exception):
    pass


def _write_file_atomic(path, data: bytes) -> dict:
    from .runtime.resume_files import write_atomic
    return write_atomic(path, data)


def _verify_file(path, rec, what):
    from .runtime.resume_files import ResumeFileError, verify
    try:
        return verify(path, rec, what)
    except ResumeFileError as e:
        raise _ResumeError(str(e))


def _fp_identity(m, instance, idx, methods, sched=None) -> dict:
    """force_provider 运行的模块身份(2026-12-16,P0.2):新开的运行写 identity.json,续跑逐项比对。
    protocol.schedule:规范化的事件调度(report / update / save)。续跑时改了调度(如 update 100 → 150),步号会按新表
    接着算(100 → 300 → 450 → 600),与连续跑的任何一种都不同,所以作为身份比对(2026-12-16 用户转来的复核发现)。"""
    out = {"manifest": {k: m.get(k) for k in ("name", "version", "kind", "abi_version")},
            "adapter": {"type": (m.get("adapter") or {}).get("type"),
                        "builder": ((m.get("adapter") or {}).get("options") or {}).get("builder")},
            "instance": json.loads(json.dumps(instance, sort_keys=True, default=str)),
            "force_indices": list(idx), "local_methods": sorted(mt.name for mt in methods)}
    if sched is not None:
        out["protocol"] = {"schedule": sched.spec()}
    return out


def _fp_identity_diffs(old, new, path="", out=None) -> list:
    out = [] if out is None else out
    if isinstance(old, dict) and isinstance(new, dict):
        for k in sorted(set(old) | set(new)):
            p = f"{path}.{k}" if path else k
            if k not in old:
                out.append(f"{p}: not in the recorded identity")
            elif k not in new:
                out.append(f"{p}: no longer given")
            else:
                _fp_identity_diffs(old[k], new[k], p, out)
    elif old != new:
        out.append(f"{path}: {old!r} -> {new!r}")
    return out


def _fp_check_resume(outdir, state_path, csv_path, legacy_chk, context, methods, identity=None):
    """force_provider 续跑输入的全部校验(2026-12-16,P0.1;只读输出目录,只改 Context)。返回 (step, local_state, chk)。
    出错抛 _ResumeError(消息说明哪一项、怎么处理)。identity:本次运行的 _fp_identity;输出里有 identity.json 时逐项比对,
    没有(2026-12-16 前写的)只提示。"""
    import numpy as np
    ip = os.path.join(outdir, "identity.json")
    if identity is not None:
        if os.path.isfile(ip):
            try:
                old = json.load(open(ip))
            except Exception as e:  # noqa: BLE001
                raise _ResumeError(f"{ip} is unreadable ({e!r})")
            if "protocol" in identity and "protocol" not in old:  # identity.json written before the protocol was recorded
                print(f"NOTE: {ip} has no 'protocol' (written before it was recorded): the event schedule is not checked")
                identity = {k: v for k, v in identity.items() if k != "protocol"}
            diffs = _fp_identity_diffs(old, identity)
            if diffs:
                raise _ResumeError("the run identity (module or event schedule) changed since this output was written:\n  "
                                   + "\n  ".join(diffs))
        else:
            print(f"NOTE: {outdir} has no identity.json (written before 2026-12-16): the module identity is not checked")
    try:
        saved = json.load(open(state_path))
        step = int(saved["step"])
        if step < 0:
            raise ValueError(step)
    except Exception as e:  # noqa: BLE001
        raise _ResumeError(f"{state_path} is unreadable or has no valid 'step' ({e!r})")
    named = saved.get("checkpoint")
    chk = os.path.join(outdir, named) if named else legacy_chk
    if not os.path.isfile(chk):
        raise _ResumeError(f"{state_path} (step {step}) points to {os.path.basename(chk)}, which is missing; restore it, "
                           f"or move the directory away to start over")
    files = saved.get("files") or {}
    data = _verify_file(chk, files.get("checkpoint"), "checkpoint")
    try:
        context.loadCheckpoint(data)
    except Exception as e:  # noqa: BLE001 - truncated / corrupted file, or a checkpoint of another system
        raise _ResumeError(f"{os.path.basename(chk)} cannot be loaded into this system ({e!r})")
    if context.getStepCount() != step:
        raise _ResumeError(
            f"{os.path.basename(chk)} is at step {context.getStepCount()} but {state_path} says {step}"
            + (" (checkpoint.chk of a run written before 2026-12-07, overwritten before state.json: the run was "
               "interrupted between the two writes; energies.csv rows up to the checkpoint step are valid)"
               if chk == legacy_chk else ""))
    names = [mt.name for mt in methods]
    local = saved.get("local")
    if not methods:
        if local:
            raise _ResumeError(f"{state_path} has in-process method state ({local}) but the module now registers no "
                               f"method; the run was written with another module configuration")
        return step, None, chk
    lf = os.path.join(outdir, local) if local else None
    if lf is None or not os.path.isfile(lf):
        raise _ResumeError(f"the module has in-process methods {names} but {state_path} names "
                           + (f"{local}, which is missing" if local else "no local_<step>.npz (run written without them)"))
    import io
    raw = _verify_file(lf, files.get("local"), "method state")
    try:
        with np.load(io.BytesIO(raw)) as z:
            arrays = {k: np.array(z[k]) for k in z.files}
    except Exception as e:  # noqa: BLE001
        raise _ResumeError(f"{local} is unreadable ({e!r})")
    saved_names = sorted({k.split("/", 1)[0] for k in arrays})
    if saved_names != sorted(names):
        raise _ResumeError(f"{local} holds state of methods {saved_names}, the module registers {sorted(names)}")
    local_state = {n: {k.split("/", 1)[1]: v for k, v in arrays.items() if k.split("/", 1)[0] == n} for n in names}
    for mt in methods:
        check = getattr(mt, "validate", None)
        if check is not None:
            try:
                check(local_state[mt.name])
            except Exception as e:  # noqa: BLE001
                raise _ResumeError(f"{local}: state of {mt.name!r} does not fit the current method ({e})")
    return step, local_state, chk


def _run_force_provider(m: dict, instance: dict, args) -> int:
    """force_provider + adapter openmm_force（CONTRACT v0.2 §3.7）：driver 给 MD 侧（不含模块的力），runtime 用
    molink.forces.attach 把模块的 Force 加进 System、建 Context、按 report_interval 推进。每段写一行能量
    （energies.csv）、存 OpenMM checkpoint 与 state.json；同一 --out 再跑从最后的 checkpoint 续（同 periodic 路径）。
    用户 2026-11-19："下一步就补 molink run 的 force_provider + openmm_force 执行入口。"
    """
    atype = (m.get("adapter") or {}).get("type")
    if atype != "openmm_force":
        print(f"force_provider with adapter {atype!r} is not executable by `molink run` (native_c_abi goes through "
              "the v0.1 build/plan toolchain; python_callable is not supported); only openmm_force runs here",
              file=sys.stderr)
        return 2
    if not args.driver:
        print("`molink run` force_provider needs --driver module:func returning the MD side (system without the "
              "module force, positions, integrator, platform); demo: molink.runtime.demo:build_force_provider_md",
              file=sys.stderr)
        return 2
    if not args.total_steps or args.total_steps < 1:
        print("`molink run` needs --total-steps >= 1", file=sys.stderr)
        return 2
    try:
        build = _load_driver(args.driver)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    try:
        bundle = build(m, instance)
    except Exception as e:  # noqa: BLE001
        print(f"driver {args.driver!r} failed: {e!r}", file=sys.stderr)
        return 1
    missing = [k for k in ("system", "positions", "integrator") if k not in bundle]
    if missing:
        print(f"driver bundle lacks {missing} (needs system, positions, integrator; platform defaults to CUDA)",
              file=sys.stderr)
        return 2
    import numpy as np
    import openmm as mm
    import openmm.unit as u
    from .forces import OpenMMForceAdapterError, attach

    # HamiltonianIR 准入核对（H2，ADR-008；可选：实例写了 admission 块才查，同 observer 路径）
    from .forces.admission import AdmissionRefused, check_force_admission
    from .runtime import commit_checks
    try:
        admission = check_force_admission(m, args.manifest, instance)
    except AdmissionRefused as e:
        print(f"refused by HamiltonianIR admission: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - bad admission config / unreadable files
        print(f"admission check failed: {e!r}", file=sys.stderr)
        return 2
    if admission["status"] == "not_admitted":
        print("NOTE: force_provider runs without HamiltonianIR admission (no admission block in the instance)")
    for w in admission.get("warnings", ()):
        print(f"WARNING admission: {w} (recorded-class change; run continues)")

    system, integrator = bundle["system"], bundle["integrator"]
    try:
        idx = attach(system, m, instance, validate=False, check_admission=False)  # cmd_run 已校验；准入上面已核对
    except (OpenMMForceAdapterError, ValueError) as e:
        print(f"module {m.get('name')!r} not attached: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - builder crashed (plugin import, model load …)
        print(f"module {m.get('name')!r} builder failed: {e!r}", file=sys.stderr)
        return 1
    from .runtime import local_methods
    methods = local_methods.take()  # 2026-12-16: in-process methods of the module (kernelcraft_region metad)
    group = instance.get("force_group")
    report = int(bundle.get("report_interval", 100))
    if report < 1:
        print("driver report_interval must be >= 1", file=sys.stderr)
        return 2
    # 2026-12-16 (PLAN_2026-12-03 底座 TODO P0.3): bundle "schedule" {report, update, save} — each a period or a list of
    # absolute steps (molink.runtime.events). Without it: every report_interval all three, and the last (partial)
    # segment too, as before. With it: the last step only saves (marked unscheduled unless it is a save step).
    from .runtime.events import EventSchedule
    sched_spec = bundle.get("schedule")
    try:
        sched = EventSchedule(sched_spec if sched_spec is not None
                              else {"report": report, "update": report, "save": report})
    except ValueError as e:
        print(f"driver schedule: {e}", file=sys.stderr)
        return 2
    if sched_spec is not None and "save" not in sched.names():
        print("driver schedule needs 'save' (the resume points)", file=sys.stderr)
        return 2
    outdir = args.out or "molink_run"
    os.makedirs(outdir, exist_ok=True)
    # 2026-12-07 (PLAN_2026-12-03 §1): checkpoint_<step>.chk, named by state.json (written last). Before, every
    # report overwrote checkpoint.chk and then state.json: an interruption between the two left the old step in
    # state.json over the new checkpoint, and the resume advanced and labelled the output from the wrong step.
    # checkpoint.chk without a name in state.json = written before 2026-12-07 (resumed when the steps agree).
    legacy_chk, state_path = os.path.join(outdir, "checkpoint.chk"), os.path.join(outdir, "state.json")
    csv_path = os.path.join(outdir, "energies.csv")
    ev_path = os.path.join(outdir, "events.csv") if sched_spec is not None else None
    platform_name = bundle.get("platform", "CUDA")
    properties = dict(bundle.get("properties") or {})
    try:
        platform = mm.Platform.getPlatformByName(platform_name)
        context = mm.Context(system, integrator, platform, properties)
    except Exception as e:  # noqa: BLE001
        print(f"cannot create the Context on {platform_name!r} {properties}: {e!r}", file=sys.stderr)
        return 1
    # 2026-12-16 (P1.4): what this run actually loaded (module libraries + safety exports, platform, device);
    # against the record made at admission (recorded class: differences warn, the registry's blocking fields decide)
    from .forces.loaded import diff_loaded, loaded_identity
    loaded = loaded_identity(context)
    loaded_diff = None
    if admission.get("loaded_at_admission"):
        loaded_diff = diff_loaded(admission["loaded_at_admission"], loaded)
        for dline in loaded_diff:
            print(f"WARNING loaded vs admission: {dline}")
    for fl in loaded.get("forces", []):
        for mod in fl.get("modules", []):
            ex = mod.get("exports") or {}
            if "jax_mlp" in os.path.basename(mod.get("library") or "") and not ex.get("molink_jax_mlp_check_overflow"):
                print(f"WARNING {mod.get('library')} has no molink_jax_mlp_check_overflow: edge-capacity overflow is not "
                      "checked before outputs and checkpoints (build of 2026-12-08 or later has it)")
    step, local_state = 0, None
    if os.path.isfile(state_path):
        # 2026-12-16 (PLAN_2026-12-03 底座 TODO P0.1): a state.json means "resume". Every resume input (state.json,
        # the checkpoint it names, the step count, in-process method state, energies.csv) is checked first; any
        # failure exits 1 before a byte of the output directory is touched. Before, a state.json whose checkpoint
        # was missing fell through to the fresh-start branch and rewrote energies.csv with only its header.
        try:
            step, local_state, chk = _fp_check_resume(outdir, state_path, csv_path, legacy_chk, context, methods,
                                                      _fp_identity(m, instance, idx, methods, sched))
        except _ResumeError as e:
            print(f"cannot resume {outdir}: {e} (nothing in {outdir} was changed)", file=sys.stderr)
            return 1
        if not _first_evaluation(context, outdir):  # 2026-12-16 (P1.4): module errors before any output changes
            return 1
        print(f"resuming from {state_path} at step {step} (a run always continues from the last checkpoint)")
        if os.path.isfile(csv_path):  # 丢掉 checkpoint 之后写的行（上次在写 csv 与存 checkpoint 之间中断）
            lines = open(csv_path).read().splitlines()
            keep = [lines[0]] + [ln for ln in lines[1:] if ln and int(ln.split(",")[0]) <= step]
            with open(csv_path, "w") as fh:
                fh.write("\n".join(keep) + "\n")
            if ev_path and os.path.isfile(ev_path):  # events after the resume point did not happen in this timeline
                lines = open(ev_path).read().splitlines()
                keep = [lines[0]] + [ln for ln in lines[1:] if ln and int(ln.split(",")[0]) <= step]
                with open(ev_path, "w") as fh:
                    fh.write("\n".join(keep) + "\n")
        else:
            print(f"NOTE: {csv_path} is missing; a new one starts at step {step}")
            with open(csv_path, "w") as fh:
                fh.write("step,time_ps,potential_kJmol,kinetic_kJmol,total_kJmol,module_kJmol\n")
    else:
        try:  # 2026-12-16 (P1.4): setVelocitiesToTemperature evaluates forces; a module failing there was a traceback
            if "box" in bundle:
                context.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in np.asarray(bundle["box"], float)])
            context.setPositions(np.asarray(bundle["positions"], float) * u.nanometer)
            if bundle.get("temperature") is not None:
                context.setVelocitiesToTemperature(float(bundle["temperature"]) * u.kelvin, int(bundle.get("seed", 0)))
        except Exception as e:  # noqa: BLE001
            print(f"cannot set the initial state (first force evaluation of the module failed): {e!r}; nothing was "
                  f"written to {outdir}", file=sys.stderr)
            return 1
        if not _first_evaluation(context, outdir):
            return 1
        with open(csv_path, "w") as fh:
            fh.write("step,time_ps,potential_kJmol,kinetic_kJmol,total_kJmol,module_kJmol\n")
        if ev_path:
            with open(ev_path, "w") as fh:
                fh.write("step,event,note\n")
        _write_file_atomic(os.path.join(outdir, "identity.json"),
                           json.dumps(_fp_identity(m, instance, idx, methods, sched), indent=1, sort_keys=True).encode())
    try:
        for mt in methods:
            mt.start(context, outdir, step, None if local_state is None else local_state[mt.name],
                     sched.periods.get("update", report))
    except Exception as e:  # noqa: BLE001
        print(f"in-process method start failed: {e!r}", file=sys.stderr)
        return 1
    kj = u.kilojoule_per_mole
    meta = {"manifest": m.get("name"), "version": m.get("version"), "adapter": "openmm_force",
            "force_indices": idx, "force_group": group, "platform": platform_name,
            "properties": {k: context.getPlatform().getPropertyValue(context, k) for k in properties},
            "n_particles": system.getNumParticles(), "integrator": type(integrator).__name__,
            "step_size_ps": integrator.getStepSize().value_in_unit(u.picosecond), "report_interval": report,
            "schedule": sched_spec,
            "total_steps": int(args.total_steps), "started_at_step": step, "admission": admission,
            "local_methods": [mt.name for mt in methods], "loaded": loaded,
            **({"loaded_diff_vs_admission": loaded_diff} if loaded_diff is not None else {})}
    t0, n_run, total = time.perf_counter(), 0, int(args.total_steps)
    check_scopes = commit_checks.scopes_of(context)

    def log_event(step_, name_, note=""):
        if ev_path:
            with open(ev_path, "a") as fh:
                fh.write(f"{step_},{name_},{note}\n")

    def save(step_, scheduled):
        lname, files = None, {}
        if methods:
            import io
            lname = f"local_{step_}.npz"
            buf = io.BytesIO()
            np.savez(buf, **{f"{mt.name}/{k}": v for mt in methods for k, v in mt.state().items()})
            files["local"] = _write_file_atomic(os.path.join(outdir, lname), buf.getvalue())
        name = f"checkpoint_{step_}.chk"
        files["checkpoint"] = _write_file_atomic(os.path.join(outdir, name), context.createCheckpoint())
        with open(state_path + ".tmp", "w") as fh:
            json.dump({"step": step_, "checkpoint": name, "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       **({"local": lname} if lname else {}), "files": files,
                       **({} if scheduled else {"scheduled": False})}, fh)
        os.replace(state_path + ".tmp", state_path)
        for f in os.listdir(outdir):  # after state.json names the new one: the others are no resume point
            if f not in (name, lname) and (f == "checkpoint.chk" or (f.startswith("checkpoint_") and f.endswith(".chk"))
                                           or (f.startswith("local_") and f.endswith(".npz"))):
                os.remove(os.path.join(outdir, f))

    try:
        while step < total:
            nxt = sched.next_after(step)
            nxt = total if nxt is None else min(nxt, total)
            integrator.step(nxt - step)
            step, n_run = nxt, n_run + (nxt - step)
            events = sched.events_at(step)
            if step == total and sched_spec is None:
                events = ["report", "update", "save"]  # as before: the last partial segment is a full boundary
            if not events and step != total:
                continue
            commit_checks.run(check_scopes)  # 2026-12-08; only this Context's module checks (2026-12-16, P1.1)
            if "report" in events:
                st = context.getState(getEnergy=True)
                pe, ke = st.getPotentialEnergy().value_in_unit(kj), st.getKineticEnergy().value_in_unit(kj)
                me = (context.getState(getEnergy=True, groups={group}).getPotentialEnergy().value_in_unit(kj)
                      if group is not None else "")
                with open(csv_path, "a") as fh:
                    fh.write(f"{step},{st.getTime().value_in_unit(u.picosecond):.6f},{pe!r},{ke!r},{pe + ke!r},{me!r}\n"
                             if me != "" else
                             f"{step},{st.getTime().value_in_unit(u.picosecond):.6f},{pe!r},{ke!r},{pe + ke!r},\n")
                log_event(step, "report")
            if "update" in events:
                for mt in methods:  # new forces until the next update; state saved with the next save
                    mt.boundary(context, step)
                log_event(step, "update")
            if "save" in events:
                save(step, True)
                log_event(step, "save")
            elif step == total:  # end of this call off the save grid: an extra resume point, marked as such
                save(step, False)
                log_event(step, "save", "unscheduled(end)")
    except Exception as e:  # noqa: BLE001 - run errors: report, keep the checkpoint for resume
        print(f"run failed at step {step}: {e!r} (the last checkpoint in {outdir} is intact; rerun the same command "
              "to resume)", file=sys.stderr)
        return 1
    wall = time.perf_counter() - t0
    meta.update(finished_at_step=step, steps_this_call=n_run, wall_s=round(wall, 3),
                ms_per_step=round(wall / n_run * 1e3, 4) if n_run else None)
    with open(os.path.join(outdir, "run.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"done: {m.get('name')} force(s) {idx} on {platform_name}, step {step}, "
          f"{meta['ms_per_step']} ms/step this call; outputs in {outdir}/ (energies.csv, run.json, state.json, checkpoint_{step}.chk)")
    return 0


def cmd_run(args) -> int:
    """Unified job entry: validate the manifest (v0.1/v0.2), dispatch by kind (CONTRACT v0.2 §5)."""
    from .manifest import load_manifest, validate_manifest
    try:
        m = load_manifest(args.manifest)
    except Exception as e:  # noqa: BLE001
        print(f"cannot load manifest {args.manifest!r}: {e!r}", file=sys.stderr)
        return 2
    res = validate_manifest(m, subject=args.manifest)
    if not res.ok:
        print(res.summary(), file=sys.stderr)
        return 2
    if res.demoted_to_opaque:
        for reason in res.demoted_to_opaque:
            print(f"NOTE opaque: {reason}")
    instance = {}
    if args.instance:
        try:
            with open(args.instance) as fh:
                instance = json.load(fh)
        except Exception as e:  # noqa: BLE001
            print(f"cannot load instance {args.instance!r}: {e!r}", file=sys.stderr)
            return 2
    kind = m["kind"]
    if kind == "observer":
        from .observer.manifest_v02 import validate_instance
        errs = validate_instance(m, instance)
        if errs:
            print(f"instance {args.instance!r} invalid:", file=sys.stderr)
            for e in errs:
                print(f"  {e}", file=sys.stderr)
            return 2
        return _run_observer(m, instance, args)
    if kind == "periodic_update":
        return _run_periodic(m, instance, args)
    if kind == "force_provider":
        return _run_force_provider(m, instance, args)
    print(f"kind {kind!r} validates but is not executable by `molink run`", file=sys.stderr)
    return 2


# ----------------------------------------------------------------- main -----

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="molink", description="MOLINK module/link toolchain (v0 scaffold)")
    p.add_argument("--version", action="version", version=f"molink {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("module")
    msm = sp.add_subparsers(dest="sub", required=True)
    q = msm.add_parser("inspect")
    q.add_argument("path")
    q.set_defaults(fn=cmd_module_inspect)
    q = msm.add_parser("install")
    q.add_argument("path")
    q.add_argument("--arch", default=None, help="target arch, e.g. sm_89")
    q.add_argument("--no-validate", action="store_true")
    q.set_defaults(fn=cmd_module_install)
    q = msm.add_parser("list")
    q.set_defaults(fn=cmd_module_list)

    sp = sub.add_parser("build")
    sp.add_argument("--modules", required=True, help="comma-separated manifest paths or dirs")
    sp.add_argument("--profile-json", default=None, help="{task_id: {variant_id: seconds}}")
    sp.add_argument("--out", default="build")
    sp.add_argument("--single-stream", action="store_true")
    sp.add_argument("--no-force-merge", action="store_true")
    sp.set_defaults(fn=cmd_build)

    sp = sub.add_parser("plan")
    spm = sp.add_subparsers(dest="sub", required=True)
    q = spm.add_parser("validate")
    q.add_argument("plan")
    q.add_argument("--graph", default=None)
    q.set_defaults(fn=cmd_plan_validate)
    q = spm.add_parser("replay")
    q.add_argument("plan")
    q.set_defaults(fn=cmd_plan_replay)
    q = spm.add_parser("plugin")
    q.add_argument("graph", help="IR JSON from molink_backend_tasks <backend>")
    q.add_argument("--out", required=True)
    q.set_defaults(fn=cmd_plan_plugin)

    sp = sub.add_parser("cache")
    scm = sp.add_subparsers(dest="sub", required=True)
    q = scm.add_parser("list")
    q.set_defaults(fn=cmd_cache_list)
    q = scm.add_parser("invalidate")
    q.add_argument("name_or_key")
    q.set_defaults(fn=cmd_cache_invalidate)

    sp = sub.add_parser("benchmark")
    sp.add_argument("--system", default=None)
    sp.add_argument("--compare", default=None)
    sp.set_defaults(fn=cmd_benchmark)

    sp = sub.add_parser("run")
    sp.add_argument("--manifest", required=True, help="v0.1/v0.2 module manifest (YAML/JSON)")
    sp.add_argument("--instance", default=None,
                    help="instance JSON (observer: required; periodic_update: optional; force_provider: the module's "
                         "instance config, e.g. model / symbols / periodic / force_group)")
    sp.add_argument("--total-steps", type=int, default=None, dest="total_steps")
    sp.add_argument("--driver", default=None,
                    help='module:func -> (manifest, instance) -> driver bundle (periodic_update) | Simulation '
                         "(observer) | MD-side dict (force_provider); demo: molink.runtime.demo:build_periodic_bundle "
                         "/ build_observer_simulation / build_force_provider_md")
    sp.add_argument("--out", default=None,
                    help="output directory for periodic_update / force_provider (default ./molink_run)")
    sp.add_argument("--resume", action="store_true",
                    help="accepted for explicitness: a run always continues from <out>/state.json when present")
    sp.set_defaults(fn=cmd_run)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
