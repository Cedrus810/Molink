"""Scheduler v0 (CONSTRUCTION_PLAN W14): deliberately restricted freedom.

Only three degrees of freedom, so that ablation D vs C stays attributable:
  1. legal reordering (topological, longest-path priority),
  2. variant selection from measured profile (else cost hints),
  3. two-stream placement (compute vs transfer/cpu) + event graph.

No fusion, no cross-module buffer merging, no codegen. Cross-stream edges are
covered by explicit events; same-stream edges by stream order.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .ir import CycleError, Graph, Task

PLAN_VERSION = "0.1"


@dataclass
class ExecutionPlan:
    streams: dict = field(default_factory=dict)   # int stream id -> [task ids]
    events: list = field(default_factory=list)    # [{"id","after","before"}]
    variants: dict = field(default_factory=dict)  # task id -> variant id
    version: str = PLAN_VERSION

    def to_json(self) -> dict:
        return {
            "plan_version": self.version,
            "streams": {str(k): list(v) for k, v in sorted(self.streams.items())},
            "events": list(self.events),
            "variants": dict(self.variants),
        }

    @classmethod
    def from_json(cls, data: dict) -> "ExecutionPlan":
        if data.get("plan_version") != PLAN_VERSION:
            raise ValueError(f"plan_version {data.get('plan_version')!r} != {PLAN_VERSION!r}")
        return cls(
            streams={int(k): list(v) for k, v in data.get("streams", {}).items()},
            events=[dict(e) for e in data.get("events", [])],
            variants=dict(data.get("variants", {})),
            version=data.get("plan_version", PLAN_VERSION),
        )


def select_variants(graph: Graph, costs: dict | None = None) -> dict:
    """Pick one variant per task. `costs`: {task_id: {variant_id: seconds}}.
    Falls back to Variant.cost_hint, then declaration order."""
    costs = costs or {}
    chosen = {}
    for t in graph.tasks.values():
        if not t.variants:
            continue
        table = costs.get(t.id, {})

        def key(item):
            idx, v = item
            if v.id in table:
                return (0, table[v.id], idx)
            if v.cost_hint is not None:
                return (1, v.cost_hint, idx)
            return (2, 0.0, idx)  # no data: keep declaration order

        _, best = min(list(enumerate(t.variants)), key=key)
        chosen[t.id] = best.id
        t.device = best.device  # placement follows the selected variant
    return chosen


def _task_cost(t: Task, variants: dict, costs: dict) -> float:
    if t.id in costs:
        table = costs[t.id]
        vid = variants.get(t.id)
        if vid in table:
            return float(table[vid])
        if table:
            return min(float(v) for v in table.values())
    for v in t.variants:
        if v.cost_hint is not None:
            return float(v.cost_hint)
    return 1.0


def _priorities(graph: Graph, variants: dict, costs: dict) -> dict:
    """Longest path to a sink (critical-path heuristic)."""
    order = graph.topo_order()
    prio = {tid: 0.0 for tid in order}
    for tid in reversed(order):
        best_succ = max((prio[s] for s in graph.successors(tid)), default=0.0)
        prio[tid] = _task_cost(graph.tasks[tid], variants, costs) + best_succ
    return prio


def _stream_for(t: Task, n_streams: int) -> int:
    if n_streams <= 1:
        return 0
    if t.kind == "transfer" or t.device == "cpu":
        return 1
    return 0


def make_plan(graph: Graph, costs: dict | None = None, variants: dict | None = None,
              n_streams: int = 2) -> ExecutionPlan:
    """List-schedule onto streams. Edges within a stream are respected by
    construction (a task is only scheduled after all its producers are done);
    cross-stream edges get explicit events."""
    costs = costs or {}
    variants = variants if variants is not None else select_variants(graph, costs)
    prio = _priorities(graph, variants, costs)

    indeg = {tid: 0 for tid in graph.tasks}
    for e in graph.edges:
        indeg[e.dst] += 1

    import heapq
    ready = [(-prio[t], t) for t, d in indeg.items() if d == 0]
    heapq.heapify(ready)

    streams: dict = {}
    done = set()
    placement: dict = {}

    while ready:
        negp, tid = heapq.heappop(ready)
        t = graph.tasks[tid]
        sid = _stream_for(t, n_streams)
        streams.setdefault(sid, []).append(tid)
        placement[tid] = sid
        done.add(tid)
        for succ in graph.successors(tid):
            indeg[succ] -= 1
            if indeg[succ] == 0:
                heapq.heappush(ready, (-prio[succ], succ))

    missing = set(graph.tasks) - done
    if missing:
        raise CycleError(f"scheduling stalled; tasks with unmet dependencies: {sorted(missing)}")

    events, seen = [], set()
    n = 0
    for e in graph.edges:
        if placement.get(e.src) != placement.get(e.dst):
            pair = (e.src, e.dst)
            if pair not in seen:
                seen.add(pair)
                n += 1
                events.append({"id": f"ev{n}", "after": e.src, "before": e.dst})

    return ExecutionPlan(streams=streams, events=events, variants=dict(variants))


def validate_plan(plan: ExecutionPlan, graph: Graph) -> list:
    """Return a list of violation strings; empty means every graph edge is
    respected by stream order + events, and the task sets match."""
    issues = []
    planned = [t for ts in plan.streams.values() for t in ts]
    if set(planned) != set(graph.tasks):
        issues.append(f"task set mismatch: planned={sorted(set(planned))} graph={sorted(graph.tasks)}")
        return issues
    if len(planned) != len(set(planned)):
        issues.append("duplicate task in plan streams")

    pos = {}
    for sid, ts in plan.streams.items():
        for i, t in enumerate(ts):
            pos[t] = (sid, i)

    edge_pairs = {(e.src, e.dst) for e in graph.edges}
    for e in graph.edges:
        s_src, i_src = pos[e.src]
        s_dst, i_dst = pos[e.dst]
        if s_src == s_dst:
            if i_src >= i_dst:
                issues.append(f"edge {e.src}->{e.dst}: same stream but out of order")
        else:
            if not any(ev["after"] == e.src and ev["before"] == e.dst for ev in plan.events):
                issues.append(f"edge {e.src}->{e.dst}: crosses streams {s_src}->{s_dst} without an event")

    # The real execution dependency graph is stream FIFO order (a task runs
    # after its in-stream predecessor) COMPOSED with the event waits. Each
    # edge above can look individually satisfied while the composition is
    # cyclic — such a plan deadlocks replay, so reject it here.
    exec_succ = {t: [] for t in set(planned)}
    exec_indeg = {t: 0 for t in set(planned)}
    for sid, ts in plan.streams.items():
        for a, b in zip(ts, ts[1:]):
            exec_succ[a].append(b)
            exec_indeg[b] += 1
    for ev in plan.events:
        if ev.get("after") in exec_succ and ev.get("before") in exec_indeg:
            exec_succ[ev["after"]].append(ev["before"])
            exec_indeg[ev["before"]] += 1
    queue = sorted(t for t, d in exec_indeg.items() if d == 0)
    seen = 0
    while queue:
        n = queue.pop()
        seen += 1
        for s in exec_succ[n]:
            exec_indeg[s] -= 1
            if exec_indeg[s] == 0:
                queue.append(s)
    if seen != len(exec_indeg):
        stuck = sorted(t for t, d in exec_indeg.items() if d > 0)
        issues.append("execution dependency cycle (stream order + events); "
                      f"deadlocked tasks: {stuck}")

    # events must reference real, planned tasks
    for ev in plan.events:
        for role in ("after", "before"):
            if ev.get(role) not in pos:
                issues.append(f"event {ev.get('id')}: {role} task {ev.get(role)!r} not in plan")
    # unused events are suspicious but not illegal
    extra = [ev["id"] for ev in plan.events
             if (ev["after"], ev["before"]) not in edge_pairs]
    if extra:
        issues.append(f"events without a corresponding cross-stream edge: {extra}")
    return issues


def replay(plan: ExecutionPlan) -> list:
    """Dry-run: deterministic launch order respecting stream order and event
    waits. Interleaves streams event-wise: a stream's head task launches only
    when all its event producers have launched; otherwise another stream
    progresses. Returns [('wait', desc) | ('launch', tid, stream), ...] — for
    CI checks and demos until the native runtime exists (Phase 3)."""
    remaining = {(ev["after"], ev["before"]) for ev in plan.events}
    launched = set()
    cursors = {sid: 0 for sid in plan.streams}
    n_total = sum(len(ts) for ts in plan.streams.values())
    order = []
    while len(launched) < n_total:
        progressed = False
        for sid in sorted(plan.streams):
            ts = plan.streams[sid]
            if cursors[sid] >= len(ts):
                continue
            tid = ts[cursors[sid]]
            if any(a not in launched for (a, b) in remaining if b == tid):
                continue  # head is blocked; let other streams progress
            for a in [a for (a, b) in remaining if b == tid]:
                order.append(("wait", f"event({a} -> {tid})"))
                remaining.discard((a, tid))
            order.append(("launch", tid, f"stream {sid}"))
            launched.add(tid)
            cursors[sid] += 1
            progressed = True
        if not progressed:
            raise CycleError("replay stalled: event deadlock in plan")
    return order
