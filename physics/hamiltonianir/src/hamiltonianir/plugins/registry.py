"""Plugin registry and retirement (ADR-007, minimal; first case JAXPBSA).

    register(registry, decl, system, report)  admitted report -> entry
    check(registry, name, decl, system)       -> RegistryCheck
    retire(registry, name, reason)            status -> retired

Layout: <registry>/<plugin name>/entry.json (current status, declaration,
identity, admission report) and history.jsonl (append-only: every
admission, supersession and retirement; nothing is ever deleted).

Identity is compared FIELD BY FIELD, never by hash (user 2026-11-18:
"A  别hash  毕竟稍微升级版本就折腾一下会疯"). Two classes:
  blocking  — declaration (minus config), config values (files: path +
              size), system key fields, tolerance policy id: a change
              refuses the run (HI-PLG-007) until re-admission;
  recorded  — config file mtimes, entry-module file, package versions:
              a change only warns.
A retired plugin is refused with HI-PLG-008.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

from hamiltonianir.errors import PluginAdmissionError
from hamiltonianir.hir.schema import PhysicalSystemDoc

_ENV_PACKAGES = ("numpy", "jax", "jaxlib", "openmm", "pydantic", "pint")


# ------------------------------------------------------------- identity

def _walk_config(value, path: str, mtimes: dict) -> Any:
    """Copy of the config with every existing-file string replaced by
    {path, size}; file mtimes go to `mtimes` (recorded class)."""
    if isinstance(value, dict):
        return {k: _walk_config(v, f"{path}.{k}", mtimes)
                for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_walk_config(v, f"{path}[{i}]", mtimes)
                for i, v in enumerate(value)]
    if isinstance(value, str) and os.path.isfile(value):
        st = os.stat(value)
        mtimes[path] = st.st_mtime_ns
        return {"path": os.path.abspath(value), "size": st.st_size}
    return value


def _system_identity(system: PhysicalSystemDoc) -> dict:
    terms = []
    for t in system.energy_terms:
        if t.table is not None:
            n = len(t.table.values)
        else:
            sel = t.selection
            n = len(sel.pairs) or len(sel.atoms) or len(sel.exclude)
        terms.append({"name": t.name, "operator": t.operator,
                      "selection": t.selection.kind, "entries": n})
    return {"name": system.name, "n_particles": len(system.particles),
            "boundary": system.boundary.type, "terms": terms}


def _entry_module_file(entry_point: str) -> str | None:
    module, _, _ = entry_point.partition(":")
    if module.endswith(".py"):
        return os.path.abspath(module) if os.path.isfile(module) else None
    import importlib.util
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        return None
    return spec.origin if spec is not None and spec.origin else None


def _file_stat(path: str | None) -> dict | None:
    if not path or not os.path.isfile(path):
        return None
    st = os.stat(path)
    return {"path": path, "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _environment() -> dict:
    out = {"python": sys.version.split()[0]}
    for pkg in _ENV_PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def plugin_identity(decl, system: PhysicalSystemDoc,
                    tolerance_policy_id: str | None) -> dict:
    """{"blocking": {...}, "recorded": {...}} for the current objects."""
    dump = decl.model_dump(mode="json")
    config = dump.pop("config", None)
    mtimes: dict = {}
    blocking = {
        "declaration": dump,
        "config": _walk_config(config, "config", mtimes)
        if config is not None else None,
        "system": _system_identity(system),
        "tolerance_policy_id": tolerance_policy_id,
    }
    recorded = {
        "config_mtime_ns": mtimes,
        "entry_module": _file_stat(_entry_module_file(decl.entry_point)),
        "environment": _environment(),
    }
    return {"blocking": blocking, "recorded": recorded}


def _named_diffs(path: str, old, new, out: list) -> None:
    if isinstance(old, dict) and isinstance(new, dict):
        for k in sorted(set(old) | set(new), key=str):
            if k not in old:
                out.append(f"{path}.{k}: new ({new[k]!r})")
            elif k not in new:
                out.append(f"{path}.{k}: removed (was {old[k]!r})")
            else:
                _named_diffs(f"{path}.{k}", old[k], new[k], out)
        return
    if isinstance(old, list) and isinstance(new, list) and \
            len(old) == len(new):
        for i, (a, b) in enumerate(zip(old, new)):
            _named_diffs(f"{path}[{i}]", a, b, out)
        return
    if old != new:
        out.append(f"{path}: {old!r} != {new!r}")


# ---------------------------------------------------------------- store

def _dir(registry, name: str) -> Path:
    if not name or "/" in name or name.startswith("."):
        raise PluginAdmissionError(f"bad plugin name {name!r} for the "
                                   "registry", code="HI-PLG-001")
    return Path(registry) / name


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True,
                              allow_nan=False))
    os.replace(tmp, path)


def _append_history(d: Path, record: dict) -> None:
    with open(d / "history.jsonl", "a") as fh:
        fh.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def load_entry(registry, name: str) -> dict | None:
    p = _dir(registry, name) / "entry.json"
    return json.loads(p.read_text()) if p.exists() else None


def register(registry, decl, system: PhysicalSystemDoc, report) -> dict:
    """Record an ADMITTED report. A previous entry of the same name is
    moved into history ("superseded"); nothing is deleted."""
    if report.verdict != "admitted" or report.plugin_name != decl.name:
        raise PluginAdmissionError(
            f"only an admitted report of plugin {decl.name!r} can be "
            f"registered (got verdict {report.verdict!r} for "
            f"{report.plugin_name!r})", code="HI-PLG-007")
    d = _dir(registry, decl.name)
    d.mkdir(parents=True, exist_ok=True)
    previous = load_entry(registry, decl.name)
    if previous is not None:
        _append_history(d, {"time": _now(), "action": "superseded",
                            "entry": previous})
    entry = {
        "name": decl.name, "status": "admitted", "admitted_at": _now(),
        "declaration": decl.model_dump(mode="json"),
        "identity": plugin_identity(decl, system, report.tolerance_policy_id),
        "report": report.to_json_dict(),
    }
    _write_json(d / "entry.json", entry)
    _append_history(d, {"time": entry["admitted_at"], "action": "admitted",
                        "identity": entry["identity"]})
    return entry


def retire(registry, name: str, reason: str) -> dict:
    """Mark the plugin retired; entry and history stay (ADR-007 3).
    Coming back requires a new admission + register."""
    d = _dir(registry, name)
    entry = load_entry(registry, name)
    if entry is None:
        raise PluginAdmissionError(f"plugin {name!r} is not registered in "
                                   f"{registry}", code="HI-PLG-007")
    if entry["status"] == "retired":
        return entry
    entry = dict(entry, status="retired", retired_at=_now(),
                 retire_reason=str(reason))
    _write_json(d / "entry.json", entry)
    _append_history(d, {"time": entry["retired_at"], "action": "retired",
                        "reason": str(reason)})
    return entry


@dataclass(frozen=True)
class RegistryCheck:
    ok: bool
    code: str | None
    message: str
    diffs: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    entry: dict | None = field(default=None, repr=False)

    def raise_if_failed(self) -> None:
        if not self.ok:
            raise PluginAdmissionError(
                self.message + ("" if not self.diffs else
                                ":\n  " + "\n  ".join(self.diffs)),
                code=self.code)


def check(registry, name: str, decl, system: PhysicalSystemDoc,
          tolerance_policy_id: str | None = None) -> RegistryCheck:
    """May this plugin run now? Retired -> HI-PLG-008; not registered or a
    blocking identity field changed -> HI-PLG-007 with named diffs;
    recorded-class changes are returned as warnings."""
    entry = load_entry(registry, name)
    if entry is None:
        return RegistryCheck(False, "HI-PLG-007",
                             f"plugin {name!r} is not registered in "
                             f"{registry} (admit and register it first)")
    if entry["status"] == "retired":
        return RegistryCheck(False, "HI-PLG-008",
                             f"plugin {name!r} was retired at "
                             f"{entry.get('retired_at')}: "
                             f"{entry.get('retire_reason', '')}",
                             entry=entry)
    if decl.name != name:
        return RegistryCheck(False, "HI-PLG-007",
                             f"declaration name {decl.name!r} != {name!r}")
    if tolerance_policy_id is None:
        from hamiltonianir.plugins.admission import \
            tolerance_policy_id as _policy_id
        tolerance_policy_id = _policy_id(decl)  # ADR-008: by precision
    now = plugin_identity(decl, system, tolerance_policy_id)
    old = entry["identity"]
    diffs: list[str] = []
    _named_diffs("", old["blocking"], now["blocking"], diffs)
    warns: list[str] = []
    _named_diffs("", old["recorded"], now["recorded"], warns)
    diffs = [s.lstrip(".") for s in diffs]
    warns = [s.lstrip(".") for s in warns]
    if diffs:
        return RegistryCheck(False, "HI-PLG-007",
                             f"plugin {name!r} changed since its admission "
                             f"at {entry.get('admitted_at')}; re-admit it",
                             tuple(diffs), tuple(warns), entry)
    return RegistryCheck(True, None, "admitted and unchanged", (),
                         tuple(warns), entry)
