"""Legality pass v0 (CONSTRUCTION_PLAN W11): check *declarations*, never infer.

Outputs an augmented graph (derived RAW edges inserted, opaque/side-effect
tasks serialized) plus diagnostics. Modules that under-declare are demoted to
opaque per ARCH §5.1 — they are never silently scheduled as if transparent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .ir import Graph
from .manifest import side_effect_declared

# kernel 级调度管线只消费 v0.1 force_provider manifest;统一校验器(manifest.py)还认
# v0.2 的 periodic_update / observer(契约 v0.2 §3.2),那些 kind 根本不进 build。
SCHEDULING_ABIS = {"0.1"}


@dataclass
class Diagnostic:
    severity: str      # error | warning | info
    rule: str
    message: str
    subject: str | None = None

    def __str__(self) -> str:
        loc = f" ({self.subject})" if self.subject else ""
        return f"[{self.severity.upper():7s}] {self.rule}: {self.message}{loc}"


@dataclass
class LegalityReport:
    diagnostics: list = field(default_factory=list)
    demoted_to_opaque: list = field(default_factory=list)   # module names
    graph: Graph | None = None                              # augmented copy

    @property
    def errors(self) -> list:
        return [d for d in self.diagnostics if d.severity == "error"]

    @property
    def warnings(self) -> list:
        return [d for d in self.diagnostics if d.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        lines = [f"legality: {'OK' if self.ok else 'FAILED'}"
                 + (f", {len(self.demoted_to_opaque)} module(s) demoted to opaque"
                    if self.demoted_to_opaque else "")]
        lines += [f"  {d}" for d in self.diagnostics]
        return "\n".join(lines)


def check(graph: Graph, manifests: dict | None = None) -> LegalityReport:
    """`manifests` maps module name -> manifest dict. Returns report with an
    augmented graph copy. Errors do not stop the pass; caller decides."""
    manifests = manifests or {}
    rep = LegalityReport()
    g = graph.copy()

    # ---- G1: every referenced buffer exists -------------------------------
    for t in g.tasks.values():
        for b in t.inputs + t.outputs:
            if b not in g.buffers:
                rep.diagnostics.append(Diagnostic(
                    "error", "G1.buffer-unknown",
                    f"task references undeclared buffer {b!r}", t.id))

    # ---- G2: multiple writers need explicit WAW edges ---------------------
    writers = {}
    for t in g.tasks.values():
        for b in t.outputs:
            writers.setdefault(b, []).append(t.id)
    for b, ws in sorted(writers.items()):
        if len(ws) > 1:
            declared_pairs = {(s, d) for (s, d, ty) in g.edge_set() if ty == "WAW"}
            for i, a in enumerate(ws):
                for c in ws[i + 1:]:
                    if (a, c) not in declared_pairs and (c, a) not in declared_pairs:
                        rep.diagnostics.append(Diagnostic(
                            "error", "G2.multi-writer",
                            f"buffer {b!r} written by {a!r} and {c!r} without a WAW edge", b))

    # ---- G3: missing producer->consumer order => insert RAW (info) --------
    for src, dst in g.derived_raw_pairs():
        g.add_edge(src, dst, "RAW")
        rep.diagnostics.append(Diagnostic(
            "info", "G3.derived-raw",
            f"inserted implied RAW edge {src!r} -> {dst!r}", dst))

    # ---- G4: task read/write sets must honour manifest access/owner -------
    # A task may only write buffers its own module declares with write access,
    # and only read buffers declared readable; shared (non-module-owned)
    # buffers it touches without declaring count as violations too. Buffers
    # the lowering auto-created for this module (owner=module, undeclared) are
    # the v0 lowering convenience and stay out of scope here.
    for t in g.tasks.values():
        if not t.module:
            continue
        m = manifests.get(t.module)
        if m is None:
            continue  # M1 reports the missing manifest
        declared = m.get("buffers") or {}
        for b in t.outputs:
            d = declared.get(_buffer_local_name(b, t.module))
            if d is not None and not isinstance(d, dict):
                rep.diagnostics.append(Diagnostic(
                    "error", "G4.buffer-desc",
                    f"buffer {b!r} descriptor is not a mapping", t.id))
                continue
            if d is not None:
                if d.get("access") not in ("write", "readwrite"):
                    rep.diagnostics.append(Diagnostic(
                        "error", "G4.write-access",
                        f"task writes buffer {b!r} declared access={d.get('access')!r}", t.id))
                continue
            buf = g.buffers.get(b)
            if buf is not None and buf.owner != "module":
                rep.diagnostics.append(Diagnostic(
                    "error", "G4.write-access",
                    f"task writes {buf.owner}-owned buffer {b!r} not declared by module "
                    f"{t.module!r}", t.id))
        for b in t.inputs:
            d = declared.get(_buffer_local_name(b, t.module))
            if d is not None and not isinstance(d, dict):
                rep.diagnostics.append(Diagnostic(
                    "error", "G4.buffer-desc",
                    f"buffer {b!r} descriptor is not a mapping", t.id))
                continue
            if d is not None:
                if d.get("access") not in ("read", "readwrite"):
                    rep.diagnostics.append(Diagnostic(
                        "error", "G4.read-access",
                        f"task reads buffer {b!r} declared access={d.get('access')!r}", t.id))
                continue
            buf = g.buffers.get(b)
            if buf is not None and buf.owner != "module":
                rep.diagnostics.append(Diagnostic(
                    "error", "G4.read-access",
                    f"task reads {buf.owner}-owned buffer {b!r} not declared by module "
                    f"{t.module!r}", t.id))

    # ---- M-group: module-level manifest checks ----------------------------
    for t in g.tasks.values():
        if not t.module:
            continue
        m = manifests.get(t.module)
        if m is None:
            rep.diagnostics.append(Diagnostic(
                "error", "M1.manifest-missing",
                f"no manifest provided for module {t.module!r}", t.id))
            _demote(rep, g, t.module, "manifest missing at legality time")
            continue
        if m.get("abi_version") not in SCHEDULING_ABIS:
            _demote(rep, g, t.module,
                    f"abi_version {m.get('abi_version')!r} unsupported")
        physics = m.get("physics") or {}
        if physics.get("time_policy") != "same_step":
            rep.diagnostics.append(Diagnostic(
                "error", "M3.time-policy",
                f"module {t.module!r} declares time_policy={physics.get('time_policy')!r}",
                t.id))
        uis = physics.get("update_interval_steps")
        if isinstance(uis, bool) or not isinstance(uis, int) or uis < 1:
            rep.diagnostics.append(Diagnostic(
                "error", "M3.update-interval",
                f"module {t.module!r} declares update_interval_steps={uis!r}", t.id))
        missing = [k for k in ("precision_policy", "energy_units", "force_units", "position_units")
                   if k not in physics]
        if missing:
            _demote(rep, g, t.module,
                    f"physics under-declared (missing {', '.join(missing)}; ARCH §5.1)")
        side = m.get("side_effects") or {}
        required = {"atom_order", "pbc", "neighbor_policy", "force_accumulation",
                    "collectives", "determinism", "cuda_graph_invalidation"}
        missing = [k for k in required
                   if k not in side or not side_effect_declared(side[k])]
        if missing:
            _demote(rep, g, t.module,
                    f"side-effect contract incomplete (missing/empty: {', '.join(sorted(missing))})")

    # ---- M5: no_global_reschedule => chain module tasks in topo order -----
    topo = None
    for name in sorted({t.module for t in g.tasks.values() if t.module}):
        m = manifests.get(name) or {}
        sched = m.get("scheduling") or {}
        if sched.get("allow_global_reschedule", False) is False:
            topo = topo or g.topo_order()
            mine = [t for t in topo if t in g.tasks and g.tasks[t].module == name]
            for a, c in zip(mine, mine[1:]):
                if not _has_edge(g, a, c):
                    g.add_edge(a, c, "EVENT")
                    rep.diagnostics.append(Diagnostic(
                        "info", "M5.no-reschedule",
                        f"serialized {a!r} -> {c!r} (allow_global_reschedule=false)", name))

    # ---- M6: opaque / side-effect tasks serialized globally ---------------
    topo = g.topo_order()
    serial = [tid for tid in topo
              if tid in g.tasks and not g.tasks[tid].reorderable]
    for a, c in zip(serial, serial[1:]):
        if not _has_edge(g, a, c):
            g.add_edge(a, c, "EVENT")
    if len(serial) > 1:
        rep.diagnostics.append(Diagnostic(
            "info", "M6.side-effect-chain",
            f"serialized {len(serial)} non-reorderable task(s): {serial}"))

    rep.graph = g
    return rep


def _has_edge(g: Graph, src: str, dst: str) -> bool:
    return any(e.src == src and e.dst == dst for e in g.edges)


def _buffer_local_name(buffer_name: str, module: str) -> str:
    """Module-owned buffers are namespaced '<module>/<name>' after combine();
    external shared buffers keep their plain manifest name."""
    prefix = f"{module}/"
    return buffer_name[len(prefix):] if buffer_name.startswith(prefix) else buffer_name


def _demote(rep: LegalityReport, g: Graph, module: str, reason: str) -> None:
    if module not in rep.demoted_to_opaque:
        rep.demoted_to_opaque.append(module)
        rep.diagnostics.append(Diagnostic(
            "warning", "M.demote-opaque",
            f"module {module!r} demoted to opaque: {reason}", module))
    for t in g.tasks.values():
        if t.module == module:
            t.opaque = True
