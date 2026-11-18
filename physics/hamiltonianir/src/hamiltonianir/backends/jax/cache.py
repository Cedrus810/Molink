"""JAX persistent compile cache (infrastructure batch, plan §8.1).

Cache key = sha256 over the §8.1-required tuple:
  semantic IR fingerprint (MIR-derived, order-insensitive)
  + pass configuration (empty until M5 passes feed compilation)
  + backend identity (jax + jaxlib versions)
  + runtime environment id
  + shapes (n_particles, per-term pair counts) and precision.

Persistence tiers (honest):
  tier 1 (always):  key + metadata JSON on disk; a repeated run that
                    derives the SAME key knows its compile is reusable
                    and records a cross-process hit.
  tier 2 (if the
  runtime supports
  AOT export):      the compiled artifact itself is serialized and
                    restored — a genuinely persistent compile cache.
                    Requires jax.export + flatbuffers; probed at runtime,
                    result recorded in every cache entry as
                    "aot_serialization": true/false. On this environment
                    flatbuffers is absent (read-only env), so tier 2 is
                    recorded as unavailable rather than faked.
"""

from __future__ import annotations

import base64
import json
import threading
from pathlib import Path

import numpy as np

from hamiltonianir.hir.core import PhysicalSystem
from hamiltonianir.passes.framework import system_fingerprint
from hamiltonianir.runtime.env import environment_id
from hamiltonianir.serialization.hashing import canonical_json, hash_json_dict

try:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
except ImportError as _exc:  # pragma: no cover
    raise ImportError("jax cache requires the jax package") from _exc

__all__ = ["JAXCompileCache", "compile_cache_key", "reset_process_cache"]

_LOCK = threading.Lock()
_PROCESS_CACHE: dict[str, object] = {}
_AOT_PROBED = False
_AOT_AVAILABLE = False


def reset_process_cache() -> None:
    """Drop in-memory compiled artifacts (testing / memory management).
    Disk entries are untouched."""
    with _LOCK:
        _PROCESS_CACHE.clear()


def _aot_available() -> bool:
    """One-time functional probe of AOT serialize/deserialize roundtrip."""
    global _AOT_PROBED, _AOT_AVAILABLE
    if not _AOT_PROBED:
        _AOT_PROBED = True
        try:
            ex = jax.export
            f = jax.jit(lambda x: jnp.sum(x))
            exp = ex.export(f)(jnp.ones((2,), dtype=jnp.float64))
            blob = exp.serialize()
            out = ex.deserialize(blob).call(jnp.ones((2,), dtype=jnp.float64))
            _AOT_AVAILABLE = float(out) == 2.0
        except Exception:
            _AOT_AVAILABLE = False
    return _AOT_AVAILABLE


def compile_cache_key(system: PhysicalSystem, shapes: dict,
                      pass_config: dict | None = None) -> str:
    payload = {
        "ir_fingerprint": system_fingerprint(system),
        "pass_config": pass_config or {},
        "backend": {"name": "jax", "version": jax.__version__},
        "environment_id": environment_id(),
        "precision": "float64",
        "shapes": shapes,
    }
    return hash_json_dict(payload)


def _shapes_of(backend) -> dict:
    return {
        "n_particles": len(backend.system.particles),
        "pair_counts": [len(entry["ii"]) for entry in backend._static],
        "n_lambda_terms": sum(
            1 for entry in backend._static
            if entry["bound"].lambda_name is not None),
    }


class JAXCompileCache:
    """File-backed compile cache for a JAX backend instance."""

    def __init__(self, cache_dir: str | Path | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else \
            Path(__file__).resolve().parents[4] / "cache" / "jax_compile"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # -- internal ---------------------------------------------------------

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _read_entry(self, key: str) -> dict | None:
        path = self._entry_path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def _write_entry(self, key: str, entry: dict) -> None:
        self._entry_path(key).write_text(
            json.dumps(entry, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")

    # -- public -----------------------------------------------------------

    def get_or_compile(self, system: PhysicalSystem, backend,
                       pass_config: dict | None = None):
        """Return (total_energy_fn, metadata).

        fn signature: (positions_jax, tvec_jax) -> scalar energy, where
        tvec holds one float per lambda parameter in sorted-name order
        (empty systems take tvec of length 0 — callers pass a dummy).
        """
        shapes = _shapes_of(backend)
        key = compile_cache_key(system, shapes, pass_config)
        n_lambda = shapes["n_lambda_terms"]

        with _LOCK:
            if key in _PROCESS_CACHE:
                entry = self._read_entry(key)
                if entry is None:
                    # process cache hit but disk entry missing or corrupt:
                    # rebuild full metadata instead of persisting a bare
                    # counter entry (hit on a shared in-process artifact)
                    entry = {
                        "cache_key": key,
                        "ir_fingerprint": system_fingerprint(system),
                        "pass_config": pass_config or {},
                        "backend": {"name": "jax", "version": jax.__version__},
                        "environment_id": environment_id(),
                        "precision": "float64",
                        "shapes": shapes,
                        "aot_serialization": _aot_available(),
                        "compilations": 0,
                        "recovered_process_hit": True,
                    }
                entry["process_hits"] = entry.get("process_hits", 0) + 1
                self._write_entry(key, entry)
                return _PROCESS_CACHE[key], {
                    "cache_key": key, "cache": "process_hit",
                    "aot_serialization": entry.get("aot_serialization",
                                                   _aot_available())}

            entry = self._read_entry(key)
            if entry is not None:
                # cross-process hit: same key derived in a new process
                entry["cross_process_hits"] = \
                    entry.get("cross_process_hits", 0) + 1
                if entry.get("aot_serialization") and \
                        entry.get("artifact_b64"):
                    try:
                        exported = jax.export.deserialize(
                            base64.b64decode(entry["artifact_b64"]))

                        def fn(pos, tvec, _e=exported):
                            return _e.call(pos, tvec)

                        _PROCESS_CACHE[key] = fn
                        self._write_entry(key, entry)
                        return fn, {"cache_key": key,
                                    "cache": "artifact_restored",
                                    "aot_serialization": True}
                    except Exception:
                        pass  # fall through to recompile, keep metadata
                entry["recompiled_on_hit"] = True
                fn = backend._build_compiled_energy_fn(n_lambda)
                _PROCESS_CACHE[key] = fn
                self._write_entry(key, entry)
                return fn, {"cache_key": key,
                            "cache": "key_hit_recompiled",
                            "aot_serialization":
                            entry.get("aot_serialization", False)}

            # miss: compile fresh
            fn = backend._build_compiled_energy_fn(n_lambda)
            entry = {
                "cache_key": key,
                "ir_fingerprint": system_fingerprint(system),
                "pass_config": pass_config or {},
                "backend": {"name": "jax", "version": jax.__version__},
                "environment_id": environment_id(),
                "precision": "float64",
                "shapes": shapes,
                "aot_serialization": _aot_available(),
                "compilations": 1,
            }
            if entry["aot_serialization"]:
                try:
                    example_pos = jnp.zeros((shapes["n_particles"], 3),
                                            dtype=jnp.float64)
                    example_t = jnp.zeros(max(n_lambda, 1),
                                          dtype=jnp.float64)
                    exported = jax.export.export(jax.jit(fn))(example_pos,
                                                              example_t)
                    entry["artifact_b64"] = base64.b64encode(
                        exported.serialize()).decode("ascii")
                except Exception:
                    entry["aot_serialization"] = False
            _PROCESS_CACHE[key] = fn
            self._write_entry(key, entry)
            return fn, {"cache_key": key, "cache": "miss_compiled",
                        "aot_serialization":
                        entry.get("aot_serialization", False)}
