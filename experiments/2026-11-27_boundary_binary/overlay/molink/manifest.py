"""Module manifest loading + declarative validation (MOLINK ABI 0.1 + 0.2).

Validation is *declarative only* (CONSTRUCTION_PLAN W11): we check what the
manifest states, never infer safety. Missing side-effect contract fields
(ARCH §5.1) demote the module to opaque mode instead of guessing.

R4 unification (docs/CONTRACT_v0.2.md §7): abi "0.1" keeps the original
force_provider path verbatim; abi "0.2" dispatches on kind (§3.2) and checks
the kind × timing.policy combination table (§3.3):

    force_provider   -> same_step; kernel sections required for native_c_abi
    periodic_update  -> segment_boundary (validated here: §3.3-§3.9)
    observer         -> delegated to molink.observer.manifest_v02 (one locked
                        combination: lagged + sidecar + python_callable)

The observer delegation is lazy so that `import molink` stays light (no numpy).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

SUPPORTED_ABI = {"0.1", "0.2"}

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
# v0.1 manifests (all ten kernel sections, same_step) stay force_provider-only;
# v0.2 adds periodic_update / observer (CONTRACT v0.2 §3.2).
V01_KINDS = {"force_provider"}
KNOWN_KINDS = {"force_provider", "periodic_update", "observer"}
KNOWN_FORCE_SEMANTICS = {"conservative_gradient", "explicit_force"}
KNOWN_VARIANT_DEVICES = {"cuda", "cpu", "external"}

# ARCH §5.1 side-effect contract. Any field missing here => opaque mode.
SIDEEFFECT_FIELDS = {
    "atom_order", "pbc", "neighbor_policy", "force_accumulation",
    "collectives", "determinism", "cuda_graph_invalidation",
}

# --- CONTRACT v0.2 vocabulary (§3.3-§3.9) ----------------------------------
V02_COMBOS = {
    "force_provider": {"same_step"},
    "periodic_update": {"segment_boundary"},
    "observer": {"lagged", "segment_boundary"},
}
V02_ADAPTER_TYPES = {"native_c_abi", "openmm_force", "python_callable"}
V02_SNAPSHOT_FIELDS = {"positions", "velocities", "box", "cv_values", "group_energies"}
V02_MODES = {"strict", "async_lagged"}
V02_CHECKPOINTS = {"joint", "md_only", "none"}
V02_RESUME = {"replay_pending", "fresh"}
ENTRY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*$")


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


def _pos_int(v) -> bool:
    """正整数(不含 bool);非数字返回 False 而不是抛异常(与 observer manifest_v02 的 _pos_int 同口径)。"""
    return isinstance(v, int) and not isinstance(v, bool) and v >= 1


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


# --- v0.1 force_provider path (verbatim; only wrapped into helpers) --------


def validate_manifest(m: dict, subject: str = "") -> ValidationResult:
    res = ValidationResult(subject=subject)

    if not isinstance(m, dict):
        _err(res, "top", "manifest root must be a mapping")
        return res

    if m.get("abi_version") == "0.2":
        _validate_v02(m, res)
        return res

    _validate_v01(m, res)
    return res


def _validate_v01(m: dict, res: ValidationResult) -> None:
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
    if m.get("kind") not in V01_KINDS:
        _err(res, "kind", f"{m.get('kind')!r} not in {sorted(V01_KINDS)}")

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

    # --- buffers / stages / variants / side_effects (shared helpers) --------
    _validate_v01_buffers(m, res)
    _validate_v01_stages(m, res)
    _validate_v01_variants(m, res)

    # --- scheduling ---------------------------------------------------------
    sched = m.get("scheduling") or {}
    for key in ("allow_global_reschedule", "allow_buffer_aliasing",
                "allow_cross_module_fusion", "static_shapes"):
        if key not in sched:
            _warn(res, f"scheduling.{key}",
                  "undeclared; legality will assume the conservative value (False)")

    # --- ARCH §5.1 side-effect contract: missing => opaque ------------------
    _validate_v01_side_effects(m, res)


# --- v0.2 dispatch (CONTRACT v0.2 §3.2-§3.9) -------------------------------


def _validate_v02(m: dict, res: ValidationResult) -> None:
    if not m.get("name") or not isinstance(m.get("name"), str):
        _err(res, "name", "must be a non-empty string")
    if not isinstance(m.get("version"), str) or not m.get("version"):
        _err(res, "version", "must be a non-empty string")
    kind = m.get("kind")
    if kind not in KNOWN_KINDS:
        _err(res, "kind", f"{kind!r} not in {sorted(KNOWN_KINDS)} (CONTRACT v0.2 §3.2)")
        return
    timing = m.get("timing") or {}
    if not isinstance(timing, dict):
        _err(res, "timing", "must be a mapping")
        timing = {}
    policy = timing.get("policy")
    allowed = V02_COMBOS[kind]
    if policy not in allowed:
        _err(res, "timing.policy",
             f"kind {kind!r} allows policy in {sorted(allowed)} (CONTRACT v0.2 §3.3), got {policy!r}")
    if kind == "force_provider":
        _validate_v02_force_provider(m, res)
    elif kind == "periodic_update":
        _validate_v02_periodic_update(m, res)
    else:
        from molink.observer.manifest_v02 import validate_manifest as _observer  # lazy: keep `import molink` light
        for msg in _observer(m):
            where, sep, rest = msg.partition(": ")
            _err(res, f"observer.{where}" if sep else "observer", rest if sep else msg)


def _validate_v02_adapter(m: dict, res: ValidationResult) -> str | None:
    adapter = m.get("adapter") or {}
    if not isinstance(adapter, dict):
        _err(res, "adapter", "must be a mapping")
        return None
    atype = adapter.get("type")
    if atype not in V02_ADAPTER_TYPES:
        _err(res, "adapter.type",
             f"{atype!r} not in {sorted(V02_ADAPTER_TYPES)} (CONTRACT v0.2 §3.7)")
        return None
    if "framework" in adapter and not isinstance(adapter.get("framework"), str):
        _err(res, "adapter.framework", "must be a string (none/jax/torch…)")
    return atype


def _validate_v02_snapshot(m: dict, res: ValidationResult) -> None:
    """inputs.snapshot 可选(契约 §3.4);给出则按枚举校验。"""
    inputs = m.get("inputs")
    if inputs is None:
        return
    if not isinstance(inputs, dict):
        _err(res, "inputs", "must be a mapping")
        return
    snap = inputs.get("snapshot")
    if snap is None:
        return
    if not isinstance(snap, dict):
        _err(res, "inputs.snapshot", "must be a mapping")
        return
    fields = snap.get("fields")
    if not isinstance(fields, list) or not fields or not set(fields) <= V02_SNAPSHOT_FIELDS:
        _err(res, "inputs.snapshot.fields",
             f"must be a non-empty subset of {sorted(V02_SNAPSHOT_FIELDS)} (CONTRACT v0.2 §3.4), got {fields!r}")
    if snap.get("dtype", "float64") != "float64":
        _err(res, "inputs.snapshot.dtype",
             f"runtime hands float64 (CONTRACT v0.2 §4.1 note), got {snap.get('dtype')!r}")
    units = snap.get("units")
    if units is not None:
        if not isinstance(units, dict):
            _err(res, "inputs.snapshot.units", "must be a mapping")
        else:
            length = units.get("length")
            if length is not None and length not in ("angstrom", "nm"):
                _err(res, "inputs.snapshot.units.length",
                     f'{length!r} not in ["angstrom", "nm"] (runtime converts; CONTRACT v0.2 §3.4)')
    atoms = snap.get("atoms")
    if atoms is not None and (not isinstance(atoms, dict)
                              or not ({"indices", "indices_file"} & set(atoms))):
        _err(res, "inputs.snapshot.atoms", 'must be a mapping with "indices" or "indices_file"; absent = all atoms')


def _validate_v02_process(m: dict, res: ValidationResult) -> None:
    process = m.get("process") or {}
    if not isinstance(process, dict):
        _err(res, "process", "must be a mapping")
        process = {}
    model = process.get("model")
    if model not in ("in_process", "sidecar"):
        _err(res, "process.model",
             f"{model!r} not in ['in_process', 'sidecar'] (CONTRACT v0.2 §3.5)")
    if model == "sidecar":
        entry = process.get("entry")
        if not isinstance(entry, str) or not ENTRY_RE.match(entry):
            _err(res, "process.entry", f'sidecar needs an entry "module:func", got {entry!r}')
    env = process.get("env_before_start", {})
    if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, (str, int))
                                            for k, v in env.items()):
        _err(res, "process.env_before_start",
             "若给出,必须是 {环境变量: 值} 的映射(在解释器启动前设置)")
    if not _pos_int(process.get("cpu_threads", 1)):
        _err(res, "process.cpu_threads", "若给出,必须是正整数")
    restart = process.get("restart")
    if restart is not None:
        if not isinstance(restart, dict):
            _err(res, "process.restart", "must be a mapping")
        else:
            if restart.get("on_crash", "relaunch") != "relaunch":
                _err(res, "process.restart.on_crash",
                     f'{restart.get("on_crash")!r} forbidden; only "relaunch" (CONTRACT v0.2 §3.5)')
            mr = restart.get("max_relaunch")
            if mr is not None and not _pos_int(mr):
                _err(res, "process.restart.max_relaunch", "若给出,必须是正整数")
            rp = restart.get("replay_pending")
            if rp is not None and not isinstance(rp, bool):
                _err(res, "process.restart.replay_pending", "必须是布尔值")


def _validate_v02_lifecycle(m: dict, res: ValidationResult) -> None:
    lc = m.get("lifecycle") or {}
    if not isinstance(lc, dict):
        _err(res, "lifecycle", "must be a mapping")
        lc = {}
    cp = lc.get("checkpoint", "none")
    if cp not in V02_CHECKPOINTS:
        _err(res, "lifecycle.checkpoint",
             f"{cp!r} not in {sorted(V02_CHECKPOINTS)} (CONTRACT v0.2 §3.8)")
    rs = lc.get("resume", "fresh")
    if rs not in V02_RESUME:
        _err(res, "lifecycle.resume", f"{rs!r} not in {sorted(V02_RESUME)} (CONTRACT v0.2 §3.8)")


def _validate_v02_startup(m: dict, res: ValidationResult) -> None:
    st = m.get("startup")
    if st is None:
        return
    if not isinstance(st, dict):
        _err(res, "startup", "must be a mapping")
        return
    reuse = st.get("reuse", "per_run")
    if reuse not in ("per_run", "resident"):
        _err(res, "startup.reuse", f'{reuse!r} not in ["per_run", "resident"] (CONTRACT v0.2 §3.9)')
    se = st.get("stage_env", "none")
    if se not in ("none", "local_copy"):
        _err(res, "startup.stage_env", f'{se!r} not in ["none", "local_copy"] (CONTRACT v0.2 §3.9)')


def _validate_v02_resources(m: dict, res: ValidationResult, on_critical_path: bool) -> None:
    """on_critical_path: force_provider True(必须为 true),periodic_update False(必须为 false;契约 §3.6)。"""
    resources = m.get("resources")
    if resources is None:
        return
    if not isinstance(resources, dict):
        _err(res, "resources", "must be a mapping")
        return
    gpu = resources.get("gpu")
    if gpu is None:
        return
    if not isinstance(gpu, dict):
        _err(res, "resources.gpu", "must be a mapping")
        return
    cp = gpu.get("critical_path")
    if cp is not None and cp is not on_critical_path:
        _err(res, "resources.gpu.critical_path",
             f"kind declares {'same_step (per-step critical path)' if on_critical_path else 'non-critical-path work'}: "
             f"critical_path must be {on_critical_path} (CONTRACT v0.2 §3.6)")
    memory = gpu.get("memory") or {}
    if isinstance(memory, dict) and memory.get("framework_prealloc"):
        _err(res, "resources.gpu.memory.framework_prealloc",
             "与 MD 共卡时框架预分配必须关掉(契约 §3.6)")
    mps = gpu.get("mps") or {}
    if isinstance(mps, dict) and mps:
        tp = mps.get("thread_percentage")
        if tp is not None and not (_pos_int(tp) and tp <= 100):
            _err(res, "resources.gpu.mps.thread_percentage", "若给出,必须是 [1, 100] 内整数")
        if mps.get("priority") not in (None, 0, 1):
            _err(res, "resources.gpu.mps.priority", "若给出,必须是 0 或 1")


def _validate_v02_force_provider(m: dict, res: ValidationResult) -> None:
    # physics:§4.4 形态(result / force_semantics / 三组单位);v0.1 的 time_policy /
    # update_interval_steps 并入 timing,旧写法当别名接受(CONTRACT v0.2 §3.1)
    physics = m.get("physics") or {}
    if not isinstance(physics, dict):
        _err(res, "physics", "must be a mapping")
        physics = {}
    for key in ("result", "force_semantics", "energy_units", "force_units", "position_units"):
        if key not in physics:
            _err(res, f"physics.{key}", "missing required physics declaration (CONTRACT v0.2 §3.1)")
    tp = physics.get("time_policy")
    if tp is not None and tp != "same_step":
        _err(res, "physics.time_policy",
             f"{tp!r} forbidden; force_provider is same_step (CONTRACT v0.2 §3.3)")
    uis = physics.get("update_interval_steps")
    if uis is not None and not _pos_int(uis):
        _err(res, "physics.update_interval_steps", f"{uis!r} must be an integer >= 1")
    fs = physics.get("force_semantics")
    if fs is not None and fs not in KNOWN_FORCE_SEMANTICS:
        _err(res, "physics.force_semantics",
             f"{fs!r} not in {sorted(KNOWN_FORCE_SEMANTICS)}")
    atype = _validate_v02_adapter(m, res)
    if atype == "native_c_abi":
        # §3.1: 只有 force_provider + native_c_abi 必须写 kernel 级四节
        for key in ("buffers", "stages", "variants", "scheduling"):
            if not m.get(key):
                _err(res, key, "force_provider + native_c_abi requires this section (CONTRACT v0.2 §3.1)")
        if m.get("buffers"):
            _validate_v01_buffers(m, res)
        if m.get("stages"):
            _validate_v01_stages(m, res)
        if m.get("variants"):
            _validate_v01_variants(m, res)
    # 任何 adapter:side_effects 缺失/null → demote(§3.1:可以接入,但不参与 kernel 级重排)
    _validate_v01_side_effects(m, res)
    _validate_v02_resources(m, res, on_critical_path=True)
    _validate_v02_startup(m, res)


def _validate_v02_periodic_update(m: dict, res: ValidationResult) -> None:
    timing = m.get("timing") or {}
    if not isinstance(timing, dict):
        _err(res, "timing", "must be a mapping")
        timing = {}
    if not _pos_int(timing.get("segment_steps")):
        _err(res, "timing.segment_steps",
             "policy=segment_boundary requires a positive integer segment_steps (CONTRACT v0.2 §3.3)")
    if timing.get("mode") not in V02_MODES:
        _err(res, "timing.mode",
             f"strict/async 必须标明(需求 E6);got {timing.get('mode')!r}")
    if not _pos_int(timing.get("update_stride", 1)):
        _err(res, "timing.update_stride", "若给出,必须是正整数")
    # outputs.parameters:periodic_update 的存在意义,必须有 global 和/或 tables(契约 §3.4)
    outputs = m.get("outputs") or {}
    if not isinstance(outputs, dict):
        _err(res, "outputs", "must be a mapping")
        outputs = {}
    params = outputs.get("parameters") or {}
    if not isinstance(params, dict):
        _err(res, "outputs.parameters", "must be a mapping")
        params = {}
    glob, tables = params.get("global"), params.get("tables")
    has_global = isinstance(glob, list) and bool(glob) and all(isinstance(x, str) and x for x in glob)
    has_tables = isinstance(tables, list) and bool(tables) and all(
        isinstance(t, dict) and isinstance(t.get("force"), str) and t.get("force")
        and isinstance(t.get("function"), str) and t.get("function") for t in tables)
    if not (has_global or has_tables):
        _err(res, "outputs.parameters",
             "periodic_update 必须声明 global 参数名和/或 tables(CONTRACT v0.2 §3.4)")
    if "global" in params and not has_global:
        _err(res, "outputs.parameters.global", "must be a non-empty list of non-empty strings")
    if "tables" in params and not has_tables:
        _err(res, "outputs.parameters.tables", "must be a non-empty list of {force, function} mappings")
    _validate_v02_snapshot(m, res)
    _validate_v02_process(m, res)
    _validate_v02_adapter(m, res)
    _validate_v02_lifecycle(m, res)
    _validate_v02_startup(m, res)
    _validate_v02_resources(m, res, on_critical_path=False)


# helpers shared by the v0.1 path and the v0.2 native_c_abi branch (same checks)


def _validate_v01_buffers(m: dict, res: ValidationResult) -> None:
    buffers = m.get("buffers") or {}
    if not isinstance(buffers, dict):
        _err(res, "buffers", "must be a mapping of name -> descriptor")
        return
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


def _validate_v01_stages(m: dict, res: ValidationResult) -> None:
    stages = m.get("stages") or []
    if not isinstance(stages, list) or not stages:
        _err(res, "stages", "must be a non-empty list")
        return
    _check_stages_acyclic(res, stages)
    for st in stages:
        if not st.get("outputs"):
            _err(res, f"stages.{st.get('id')}", "stage must declare outputs")


def _validate_v01_variants(m: dict, res: ValidationResult) -> None:
    variants = m.get("variants") or []
    if not isinstance(variants, list) or not variants:
        _err(res, "variants", "must be a non-empty list")
        return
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


def _validate_v01_side_effects(m: dict, res: ValidationResult) -> None:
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
