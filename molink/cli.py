"""`molink` CLI (proposed surface from ARCH §9.2, v0 subset).

Working today (no GPU needed):
  molink module inspect <dir|manifest>
  molink module install <dir> [--arch sm_89] [--no-validate]
  molink module list
  molink build --modules m1.yaml,m2.yaml [--profile-json p.json] [--out DIR]
  molink plan validate <plan.json> [--graph graph.json]
  molink plan replay <plan.json>
  molink plan plugin <tasks.json> --out DIR   (M4: MOLINKForce backend tasks)
  molink cache list
  molink cache invalidate <name|key>

Stubs (need OpenMM / GPU, raise with a pointer):
  molink benchmark ...   -> bench/run.py
  molink run ...         -> Phase 3 runtime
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


def cmd_run(args) -> int:
    print("`molink run` requires the native runtime bundle (Phase 3, not built)", file=sys.stderr)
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
    sp.add_argument("--bundle", default=None)
    sp.add_argument("--steps", type=int, default=None)
    sp.set_defaults(fn=cmd_run)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
