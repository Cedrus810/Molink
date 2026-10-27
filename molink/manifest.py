"""Module manifest loading + declarative validation (MOLINK ABI 0.1).

Validation is *declarative only* (CONSTRUCTION_PLAN W11): we check what the
manifest states, never infer safety. Missing side-effect contract fields
(ARCH §5.1) demote the module to opaque mode instead of guessing.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

SUPPORTED_ABI = {"0.1"}

REQUIRED_TOP = {
    "abi_version", "name", "version", "kind",
    "physics", "buffers", "stages", "variants", "scheduling", "compatibility",
}

REQUIRED_PHYSICS = {
    "result", "force_semantics", "evaluation_stage", "time_policy",
    "update_interval_steps", "precision_policy",
    "energy_units", "force_units", "position_units",
}

REQUIRED_BUFFER_KEYS = {"owner", "access", "location"}
KNOWN_OWNERS = {"openmm", "runtime", "module"}
KNOWN_ACCESS = {"read", "write", "readwrite"}
KNOWN_LOCATIONS = {"device", "host", "external"}
KNOWN_KINDS = {"force_provider"}
KNOWN_FORCE_SEMANTICS = {"conservative_gradient", "explicit_force"}
KNOWN_VARIANT_DEVICES = {"cuda", "cpu", "external"}

# ARCH §5.1 side-effect contract. Any field missing here => opaque mode.
SIDEEFFECT_FIELDS = {
    "atom_order", "pbc", "neighbor_policy", "force_accumulation",
    "collectives", "determinism", "cuda_graph_invalidation",
}


def side_effect_declared(value) -> bool:
    """A declared side-effect field only counts when it says something: null,
    empty string, or empty container is treated exactly like a missing field
    (ARCH §5.1: demote to opaque instead of guessing)."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict)):
        return len(value) > 0
    return True


@dataclass
class Diagnostic:
    severity: str          # "error" | "warning" | "info"
    rule: str              # e.g. "physics.time_policy"
    message: str
    subject: str | None = None

    def __str__(self) -> str:
        loc = f" ({self.subject})" if self.subject else ""
        return f"[{self.severity.upper():7s}] {self.rule}: {self.message}{loc}"


@dataclass
class ValidationResult:
    subject: str = ""
    diagnostics: list = field(default_factory=list)
    demoted_to_opaque: list = field(default_factory=list)  # reasons, not modules

    @property
    def errors(self) -> list:
        return [d for d in self.diagnostics if d.severity == "error"]

    @property
    def warnings(self) -> list:
        return [d for d in self.diagnostics if d.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def opaque_required(self) -> bool:
        return bool(self.demoted_to_opaque)

    def summary(self) -> str:
        head = f"manifest {self.subject!r}: " + ("OK" if self.ok else f"{len(self.errors)} error(s)")
        if self.demoted_to_opaque:
            head += f", opaque required ({len(self.demoted_to_opaque)} reason(s))"
        lines = [head]
        lines += [f"  {d}" for d in self.diagnostics]
        return "\n".join(lines)


def load_manifest(path: str) -> dict:
    """Load a YAML (preferred) or JSON module manifest."""
    ext = os.path.splitext(path)[1].lower()
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    if ext in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                f"cannot read YAML manifest {path}: PyYAML missing (pip install pyyaml)"
            ) from exc
        return yaml.safe_load(text)
    if ext == ".json":
        return json.loads(text)
    raise ValueError(f"unsupported manifest extension {ext!r} for {path}")


def _err(res: ValidationResult, rule: str, msg: str, subject: str | None = None) -> None:
    res.diagnostics.append(Diagnostic("error", rule, msg, subject))


def _warn(res: ValidationResult, rule: str, msg: str, subject: str | None = None) -> None:
    res.diagnostics.append(Diagnostic("warning", rule, msg, subject))


def _check_stages_acyclic(res: ValidationResult, stages: list) -> None:
    ids = []
    needs_of = {}
    for st in stages:
        sid = st.get("id")
        if not isinstance(sid, str) or not sid:
            _err(res, "stages", f"stage without valid id: {st!r}")
            continue
        ids.append(sid)
        needs_of[sid] = list(st.get("needs", []))
    unknown = {n for ns in needs_of.values() for n in ns} - set(ids)
    for n in sorted(unknown):
        _err(res, "stages", f"stage needs unknown stage {n!r}")
    # Kahn cycle check over declared needs
    indeg = {s: 0 for s in ids}
    out = {s: [] for s in ids}
    for s, ns in needs_of.items():
        for n in ns:
            if n in indeg:
                out[n].append(s)
                indeg[s] += 1
    queue = [s for s in ids if indeg[s] == 0]
    seen = 0
    while queue:
        cur = queue.pop()
        seen += 1
        for m in out[cur]:
            indeg[m] -= 1
            if indeg[m] == 0:
                queue.append(m)
    if seen != len(ids):
        _err(res, "stages", "stage dependency graph contains a cycle")


def validate_manifest(m: dict, subject: str = "") -> ValidationResult:
    res = ValidationResult(subject=subject)

    if not isinstance(m, dict):
        _err(res, "top", "manifest root must be a mapping")
        return res

    # --- top-level keys -----------------------------------------------------
    for key in sorted(REQUIRED_TOP - set(m)):
        _err(res, "top", f"missing required key {key!r}")

    # --- identity -----------------------------------------------------------
    if m.get("abi_version") not in SUPPORTED_ABI:
        _err(res, "abi_version",
             f"{m.get('abi_version')!r} not supported (supported: {sorted(SUPPORTED_ABI)})")
    if not m.get("name") or not isinstance(m.get("name"), str):
        _err(res, "name", "must be a non-empty string")
    if not str(m.get("version", "")).count(".") >= 1:
        _warn(res, "version", f"{m.get('version')!r} is not X.Y.Z-like")
    if m.get("kind") not in KNOWN_KINDS:
        _err(res, "kind", f"{m.get('kind')!r} not in {sorted(KNOWN_KINDS)}")

    # --- physics (ARCH §5) --------------------------------------------------
    physics = m.get("physics") or {}
    for key in sorted(REQUIRED_PHYSICS - set(physics)):
        _err(res, f"physics.{key}", "missing required physics declaration")
    if "time_policy" in physics and physics["time_policy"] != "same_step":
        # Hard error, not demotion: ARCH §5 "禁止偷换成上一帧". An explicit
        # null is an invalid policy, not an unspecified one (the schema enum
        # allows only "same_step").
        _err(res, "physics.time_policy",
             f"{physics['time_policy']!r} forbidden; must be 'same_step'")
    if "update_interval_steps" in physics:
        uis = physics["update_interval_steps"]
        if isinstance(uis, bool) or not isinstance(uis, int) or uis < 1:
            _err(res, "physics.update_interval_steps",
                 f"{uis!r} must be an integer >= 1")
    if physics.get("force_semantics") not in KNOWN_FORCE_SEMANTICS | {None}:
        _err(res, "physics.force_semantics",
             f"{physics.get('force_semantics')!r} not in {sorted(KNOWN_FORCE_SEMANTICS)}")
    if physics.get("precision_policy") == "mixed":
        _warn(res, "physics.precision_policy",
              "mixed precision requires a validation protocol (ARCH §11.4)")

    # --- buffers ------------------------------------------------------------
    buffers = m.get("buffers") or {}
    if not isinstance(buffers, dict):
        _err(res, "buffers", "must be a mapping of name -> descriptor")
        buffers = {}
    for bname, b in buffers.items():
        if not isinstance(b, dict):
            _err(res, f"buffers.{bname}", "descriptor must be a mapping")
            continue
        for key in sorted(REQUIRED_BUFFER_KEYS - set(b)):
            _err(res, f"buffers.{bname}", f"missing {key!r}")
        if b.get("owner") not in KNOWN_OWNERS:
            _err(res, f"buffers.{bname}", f"owner {b.get('owner')!r} not in {sorted(KNOWN_OWNERS)}")
        if b.get("access") not in KNOWN_ACCESS:
            _err(res, f"buffers.{bname}", f"access {b.get('access')!r} not in {sorted(KNOWN_ACCESS)}")
        if b.get("location") not in KNOWN_LOCATIONS:
            _err(res, f"buffers.{bname}", f"location {b.get('location')!r} not in {sorted(KNOWN_LOCATIONS)}")
        if b.get("owner") == "openmm" and b.get("access") in ("write", "readwrite"):
            _warn(res, f"buffers.{bname}",
                  "openmm-owned buffer marked writable; runtime will reject unless explicitly whitelisted")

    # --- stages -------------------------------------------------------------
    stages = m.get("stages") or []
    if not isinstance(stages, list) or not stages:
        _err(res, "stages", "must be a non-empty list")
    else:
        _check_stages_acyclic(res, stages)
        for st in stages:
            if not st.get("outputs"):
                _err(res, f"stages.{st.get('id')}", "stage must declare outputs")

    # --- variants -----------------------------------------------------------
    variants = m.get("variants") or []
    if not isinstance(variants, list) or not variants:
        _err(res, "variants", "must be a non-empty list")
    else:
        seen_ids = set()
        for v in variants:
            vid = v.get("id")
            if not vid:
                _err(res, "variants", f"variant without id: {v!r}")
                continue
            if vid in seen_ids:
                _err(res, "variants", f"duplicate variant id {vid!r}")
            seen_ids.add(vid)
            if v.get("device") not in KNOWN_VARIANT_DEVICES:
                _err(res, f"variants.{vid}", f"device {v.get('device')!r} not in {sorted(KNOWN_VARIANT_DEVICES)}")
            if v.get("device") == "cuda" and not v.get("source"):
                _err(res, f"variants.{vid}", "cuda variant needs a source")

    # --- scheduling ---------------------------------------------------------
    sched = m.get("scheduling") or {}
    for key in ("allow_global_reschedule", "allow_buffer_aliasing",
                "allow_cross_module_fusion", "static_shapes"):
        if key not in sched:
            _warn(res, f"scheduling.{key}",
                  "undeclared; legality will assume the conservative value (False)")

    # --- ARCH §5.1 side-effect contract: missing => opaque ------------------
    side = m.get("side_effects") or {}
    for key in sorted(SIDEEFFECT_FIELDS - set(side)):
        res.demoted_to_opaque.append(f"side_effects.{key} undeclared (ARCH §5.1)")
        _warn(res, f"side_effects.{key}",
              "undeclared; module must run in opaque mode, cannot be rescheduled")
    for key in sorted(SIDEEFFECT_FIELDS & set(side)):
        if side_effect_declared(side[key]):
            continue
        res.demoted_to_opaque.append(f"side_effects.{key} declared null/empty (ARCH §5.1)")
        _warn(res, f"side_effects.{key}",
              "declared as null/empty; counts as undeclared, module must run in opaque mode")

    return res
