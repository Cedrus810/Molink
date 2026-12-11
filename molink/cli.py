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
    group = instance.get("force_group")
    report = int(bundle.get("report_interval", 100))
    if report < 1:
        print("driver report_interval must be >= 1", file=sys.stderr)
        return 2
    outdir = args.out or "molink_run"
    os.makedirs(outdir, exist_ok=True)
    # 2026-12-07 (PLAN_2026-12-03 §1): checkpoint_<step>.chk, named by state.json (written last). Before, every
    # report overwrote checkpoint.chk and then state.json: an interruption between the two left the old step in
    # state.json over the new checkpoint, and the resume advanced and labelled the output from the wrong step.
    # checkpoint.chk without a name in state.json = written before 2026-12-07 (resumed when the steps agree).
    legacy_chk, state_path = os.path.join(outdir, "checkpoint.chk"), os.path.join(outdir, "state.json")
    csv_path = os.path.join(outdir, "energies.csv")
    platform_name = bundle.get("platform", "CUDA")
    properties = dict(bundle.get("properties") or {})
    try:
        platform = mm.Platform.getPlatformByName(platform_name)
        context = mm.Context(system, integrator, platform, properties)
    except Exception as e:  # noqa: BLE001
        print(f"cannot create the Context on {platform_name!r} {properties}: {e!r}", file=sys.stderr)
        return 1
    step = 0
    saved = json.load(open(state_path)) if os.path.isfile(state_path) else None
    chk = os.path.join(outdir, saved["checkpoint"]) if saved and saved.get("checkpoint") else legacy_chk
    if saved is not None and os.path.isfile(chk):
        step = int(saved["step"])
        with open(chk, "rb") as fh:
            context.loadCheckpoint(fh.read())  # 系统不一致时 OpenMM 自己报错
        if context.getStepCount() != step:  # 先核对步数，再截断 csv
            print(f"cannot resume {outdir}: {os.path.basename(chk)} is at step {context.getStepCount()} but "
                  f"{state_path} says {step}"
                  + (" (checkpoint.chk of a run written before 2026-12-07, overwritten before state.json: the run was "
                     "interrupted between the two writes; energies.csv rows up to the checkpoint step are valid)"
                     if chk == legacy_chk else ""), file=sys.stderr)
            return 1
        print(f"resuming from {state_path} at step {step} (a run always continues from the last checkpoint)")
        if os.path.isfile(csv_path):  # 丢掉 checkpoint 之后写的行（上次在写 csv 与存 checkpoint 之间中断）
            lines = open(csv_path).read().splitlines()
            keep = [lines[0]] + [ln for ln in lines[1:] if ln and int(ln.split(",")[0]) <= step]
            with open(csv_path, "w") as fh:
                fh.write("\n".join(keep) + "\n")
    else:
        if "box" in bundle:
            context.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in np.asarray(bundle["box"], float)])
        context.setPositions(np.asarray(bundle["positions"], float) * u.nanometer)
        if bundle.get("temperature") is not None:
            context.setVelocitiesToTemperature(float(bundle["temperature"]) * u.kelvin, int(bundle.get("seed", 0)))
        with open(csv_path, "w") as fh:
            fh.write("step,time_ps,potential_kJmol,kinetic_kJmol,total_kJmol,module_kJmol\n")
    kj = u.kilojoule_per_mole
    meta = {"manifest": m.get("name"), "version": m.get("version"), "adapter": "openmm_force",
            "force_indices": idx, "force_group": group, "platform": platform_name,
            "properties": {k: context.getPlatform().getPropertyValue(context, k) for k in properties},
            "n_particles": system.getNumParticles(), "integrator": type(integrator).__name__,
            "step_size_ps": integrator.getStepSize().value_in_unit(u.picosecond), "report_interval": report,
            "total_steps": int(args.total_steps), "started_at_step": step, "admission": admission}
    t0, n_run = time.perf_counter(), 0
    try:
        while step < int(args.total_steps):
            n = min(report, int(args.total_steps) - step)
            integrator.step(n)
            step, n_run = step + n, n_run + n
            st = context.getState(getEnergy=True)
            pe, ke = st.getPotentialEnergy().value_in_unit(kj), st.getKineticEnergy().value_in_unit(kj)
            me = (context.getState(getEnergy=True, groups={group}).getPotentialEnergy().value_in_unit(kj)
                  if group is not None else "")
            commit_checks.run()  # 2026-12-08: before the row and the checkpoint (jax_mlp edge overflow)
            with open(csv_path, "a") as fh:
                fh.write(f"{step},{st.getTime().value_in_unit(u.picosecond):.6f},{pe!r},{ke!r},{pe + ke!r},{me!r}\n"
                         if me != "" else
                         f"{step},{st.getTime().value_in_unit(u.picosecond):.6f},{pe!r},{ke!r},{pe + ke!r},\n")
            name = f"checkpoint_{step}.chk"
            tmp = os.path.join(outdir, name + ".tmp")
            with open(tmp, "wb") as fh:
                fh.write(context.createCheckpoint())
            os.replace(tmp, os.path.join(outdir, name))
            with open(state_path + ".tmp", "w") as fh:
                json.dump({"step": step, "checkpoint": name, "written": time.strftime("%Y-%m-%dT%H:%M:%S")}, fh)
            os.replace(state_path + ".tmp", state_path)
            for f in os.listdir(outdir):  # after state.json names the new one: the others are no resume point
                if f != name and (f == "checkpoint.chk" or (f.startswith("checkpoint_") and f.endswith(".chk"))):
                    os.remove(os.path.join(outdir, f))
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
