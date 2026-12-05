"""Scheduling IR (ARCH §6.2): Task / Edge / Buffer + Graph, JSON round-trip,
and manifest->IR lowering. First version is a data structure + serializer,
NOT a compiler framework (CONSTRUCTION_PLAN §5 design discipline).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Optional

IR_VERSION = "0.1"
EDGE_TYPES = ("RAW", "WAR", "WAW", "EVENT", "PHYSICAL", "COLLECTIVE")


class CycleError(ValueError):
    pass


@dataclass
class Buffer:
    name: str
    dtype: str = "fp32"
    shape: Optional[list] = None
    owner: str = "module"          # openmm | runtime | module
    memory_space: str = "device"   # device | host | external
    lifetime: str = "step"
    version: int = 0
    alias_policy: str = "none"


@dataclass
class Variant:
    id: str
    device: str = "cuda"           # cuda | cpu | external
    source: Optional[str] = None
    cost_hint: Optional[float] = None


@dataclass
class Task:
    id: str
    kind: str = "compute"          # compute | transfer | reduce | external
    inputs: list = field(default_factory=list)     # buffer names
    outputs: list = field(default_factory=list)    # buffer names
    device: str = "cuda"
    variants: list = field(default_factory=list)   # list[Variant]
    side_effects: list = field(default_factory=list)
    module: Optional[str] = None
    opaque: bool = False
    is_capturable: bool = False

    @property
    def reorderable(self) -> bool:
        return not (self.side_effects or self.opaque)


@dataclass
class Edge:
    src: str
    dst: str
    type: str = "RAW"

    def __post_init__(self):
        if self.type not in EDGE_TYPES:
            raise ValueError(f"unknown edge type {self.type!r} (must be one of {EDGE_TYPES})")


@dataclass
class Graph:
    tasks: dict = field(default_factory=dict)      # id -> Task
    buffers: dict = field(default_factory=dict)    # name -> Buffer
    edges: list = field(default_factory=list)      # list[Edge]

    # -- construction --------------------------------------------------------
    def add_buffer(self, buf: Buffer) -> Buffer:
        if buf.name in self.buffers:
            raise ValueError(f"buffer {buf.name!r} already exists")
        self.buffers[buf.name] = buf
        return buf

    def add_task(self, task: Task) -> Task:
        if task.id in self.tasks:
            raise ValueError(f"task {task.id!r} already exists")
        self.tasks[task.id] = task
        return task

    def add_edge(self, src: str, dst: str, type: str = "RAW") -> Edge:
        if src not in self.tasks or dst not in self.tasks:
            raise ValueError(f"edge endpoints must be existing tasks (got {src!r} -> {dst!r})")
        e = Edge(src, dst, type)
        self.edges.append(e)
        return e

    # -- queries -------------------------------------------------------------
    def edge_set(self) -> set:
        return {(e.src, e.dst, e.type) for e in self.edges}

    def producers(self, buffer_name: str) -> list:
        return [t.id for t in self.tasks.values() if buffer_name in t.outputs]

    def derived_raw_pairs(self) -> list:
        """(src, dst) pairs implied by buffer flow but not declared as an edge.
        The scheduler treats any missing producer->consumer order as a bug; the
        legality pass inserts them as RAW edges (with an info diagnostic)."""
        producers = {}
        for t in self.tasks.values():
            for b in t.outputs:
                producers.setdefault(b, []).append(t.id)
        declared = {(s, d) for (s, d, _t) in self.edge_set()}
        implied = set()
        for t in self.tasks.values():
            for b in t.inputs:
                for p in producers.get(b, ()):
                    if p != t.id and (p, t.id) not in declared:
                        implied.add((p, t.id))
        return sorted(implied)

    def topo_order(self) -> list:
        indeg = {tid: 0 for tid in self.tasks}
        succ = {tid: [] for tid in self.tasks}
        for e in self.edges:
            succ[e.src].append(e.dst)
            indeg[e.dst] += 1
        queue = sorted(t for t, d in indeg.items() if d == 0)
        order = []
        while queue:
            n = queue.pop(0)
            order.append(n)
            for m in sorted(succ[n]):
                indeg[m] -= 1
                if indeg[m] == 0:
                    queue.append(m)
        if len(order) != len(self.tasks):
            stuck = sorted(set(self.tasks) - set(order))
            raise CycleError(f"cycle in task graph; unorderable tasks: {stuck}")
        return order

    def successors(self, tid: str) -> list:
        return [e.dst for e in self.edges if e.src == tid]

    def copy(self) -> "Graph":
        return copy.deepcopy(self)

    # -- serialization -------------------------------------------------------
    def to_json(self) -> dict:
        return {
            "ir_version": IR_VERSION,
            "buffers": [asdict(b) for b in self.buffers.values()],
            "tasks": [
                {**asdict(t), "variants": [asdict(v) for v in t.variants]}
                for t in self.tasks.values()
            ],
            "edges": [asdict(e) for e in self.edges],
        }

    @classmethod
    def from_json(cls, data: dict) -> "Graph":
        if data.get("ir_version") != IR_VERSION:
            raise ValueError(f"ir_version {data.get('ir_version')!r} != {IR_VERSION!r}")
        g = cls()
        for b in data.get("buffers", []):
            g.add_buffer(Buffer(**b))
        for t in data.get("tasks", []):
            t = dict(t)
            t["variants"] = [Variant(**v) for v in t.pop("variants", [])]
            g.add_task(Task(**t))
        for e in data.get("edges", []):
            g.add_edge(e["src"], e["dst"], e["type"])
        return g


# ---------------------------------------------------------------------------
# manifest -> per-module subgraph lowering (v0: stages become tasks;
# cross-module edges only via the synthetic force-merge node in combine())
# ---------------------------------------------------------------------------

def from_manifest(manifest: dict, module_name: Optional[str] = None) -> Graph:
    name = module_name or manifest.get("name") or "module"
    prefix = f"{name}/"
    g = Graph()

    external_buffers = []
    for bname, b in (manifest.get("buffers") or {}).items():
        g.add_buffer(Buffer(
            name=bname,
            owner=b.get("owner", "module"),
            memory_space=b.get("location", "device"),
            alias_policy=str(b.get("alias_policy", "none")),
        ))
        if b.get("owner") != "module":
            external_buffers.append(bname)

    declared_buffers = set(g.buffers)
    stage_ids = {}
    for st in (manifest.get("stages") or []):
        sid = st["id"]
        tid = prefix + sid
        stage_ids[sid] = tid
        outs = list(st.get("outputs", []))
        for b in outs:
            if b not in declared_buffers:
                g.add_buffer(Buffer(name=b, owner="module"))
                declared_buffers.add(b)
        variants = [
            Variant(id=v["id"], device=v.get("device", "cuda"), source=v.get("source"))
            for v in (manifest.get("variants") or [])
        ]
        device = variants[0].device if variants else "cuda"
        g.add_task(Task(
            id=tid,
            kind="compute",
            inputs=list(external_buffers),
            outputs=outs,
            device=device,
            variants=variants,
            side_effects=list(st.get("side_effects", [])),
            module=name,
            opaque=bool(manifest.get("scheduling", {}).get("force_opaque", False)),
        ))
    for st in (manifest.get("stages") or []):
        for need in st.get("needs", []):
            g.add_edge(stage_ids[need], prefix + st["id"], "EVENT")
    return g


def combine(graphs: list, force_merge: bool = True) -> Graph:
    """Merge per-module subgraphs. Module-owned buffers are namespaced
    <module>/<buffer>; external buffers (owner openmm/runtime) are shared.
    Optionally append a synthetic force-merge reduce node."""
    out = Graph()
    for g in graphs:
        # namespace module-owned buffers; share external ones
        rename = {}
        for b in g.buffers.values():
            if b.owner == "module":
                new = f"{b.name}" if "/" in b.name else f"{_module_of(g, b.name)}/{b.name}"
                rename[b.name] = new
                nb = copy.deepcopy(b)
                nb.name = new
                out.add_buffer(nb)
            elif b.name in out.buffers:
                # Shared external buffers must agree on ownership: silently
                # keeping the first definition would hide a contract conflict.
                existing = out.buffers[b.name]
                if (existing.owner, existing.memory_space) != (b.owner, b.memory_space):
                    raise ValueError(
                        f"shared buffer {b.name!r} declared incompatibly "
                        f"(owner {existing.owner!r} vs {b.owner!r}, location "
                        f"{existing.memory_space!r} vs {b.memory_space!r}); "
                        "first-come-wins is not allowed for shared buffers")
            else:
                out.add_buffer(copy.deepcopy(b))
        for t in g.tasks.values():
            nt = copy.deepcopy(t)
            nt.inputs = [rename.get(b, b) for b in t.inputs]
            nt.outputs = [rename.get(b, b) for b in t.outputs]
            out.add_task(nt)
        for e in g.edges:
            out.add_edge(e.src, e.dst, e.type)

    if force_merge:
        force_buffers = sorted({
            b for t in out.tasks.values() if t.module
            for b in t.outputs if "force" in b
        })
        if force_buffers:
            out.add_task(Task(
                id="runtime/force_merge",
                kind="reduce",
                inputs=force_buffers,
                outputs=["runtime/forces_total"],
                device="cuda",
                module=None,
            ))
            out.add_buffer(Buffer(name="runtime/forces_total", owner="runtime"))
    return out


def _module_of(graph: Graph, buffer_name: str) -> str:
    for t in graph.tasks.values():
        if buffer_name in t.outputs and t.module:
            return t.module
    return "module"
