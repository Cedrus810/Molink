"""Autotuner (WP6 second half, infrastructure batch).

Searches a limited, declared configuration space over the three backends
(plan WP6: "首期只在有限可控参数空间内搜索"), gates every candidate on
physical correctness (tolerance_policies/autotune_gate_v1.json) BEFORE its
timing counts, times with warmup+repeats, and persists decisions keyed by
the §8.1-style tuple (IR fingerprint + backend versions + environment +
shapes + candidate list). Same conditions -> same decision (regression
test enforces).

Fallback rule: numpy_ref is always available and is the unconditional
fallback; a candidate that fails the correctness gate is rejected no
matter how fast it is ("优化回退由自动测试触发" — the broken-candidate
test covers exactly this).
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.hir.core import PhysicalSystem
from hamiltonianir.passes.framework import system_fingerprint
from hamiltonianir.runtime.env import environment_id

ROOT = Path(__file__).resolve().parents[3]
GATE_POLICY = json.loads(
    (ROOT / "tolerance_policies" / "autotune_gate_v1.json").read_text())

__all__ = ["Autotuner", "Candidate", "AutotuneDecision"]


@dataclass
class Candidate:
    """One point in the search space. `build` returns a callable
    (positions, lambdas) -> EnergyReport-like (needs total_energy,
    forces). `available()` returns False to skip (missing dependency)."""
    name: str
    build: object  # Callable[[PhysicalSystem], callable]
    available: object = staticmethod(lambda: True)


def default_candidates() -> list[Candidate]:
    def numpy_ref(system):
        itp = NumPyReferenceInterpreter(system)
        return itp.evaluate

    def openmm_platform(platform_name):
        def build(system):
            from hamiltonianir.backends.openmm import OpenMMBackend
            backend = OpenMMBackend(system, platform_name=platform_name)
            return backend.evaluate
        return build

    def jax(backend_kwargs=None):
        def build(system):
            from hamiltonianir.backends.jax import JAXBackend
            return JAXBackend(system, **(backend_kwargs or {})).evaluate
        return build

    def jax_jit(backend_kwargs=None):
        def build(system):
            from hamiltonianir.backends.jax import JAXBackend
            return JAXBackend(system,
                              **(backend_kwargs or {})).evaluate_jit
        return build

    def has_openmm():
        try:
            import openmm  # noqa: F401
            return True
        except ImportError:
            return False

    def has_jax():
        try:
            import jax  # noqa: F401
            return True
        except ImportError:
            return False

    return [
        Candidate("numpy_ref", numpy_ref, staticmethod(lambda: True)),
        Candidate("openmm/CPU", openmm_platform("CPU"), has_openmm),
        Candidate("openmm/Reference", openmm_platform("Reference"),
                  has_openmm),
        Candidate("jax/eager", jax(), has_jax),
        Candidate("jax/jit", jax_jit(), has_jax),
    ]


@dataclass
class AutotuneDecision:
    chosen: str
    cache_key: str
    cache_hit: bool
    fallback_used: bool
    results: list[dict] = field(default_factory=list)

    def to_json_dict(self) -> dict:
        return {
            "chosen": self.chosen, "cache_key": self.cache_key,
            "cache_hit": self.cache_hit, "fallback_used": self.fallback_used,
            "candidates": self.results,
        }


def _shapes_of(system: PhysicalSystem) -> dict:
    from hamiltonianir.mir import build_mir
    mir = build_mir(system)
    return {"n_particles": len(system.particles),
            "n_pair_kernels": len(mir.pair_kernels)}


class Autotuner:
    def __init__(self, cache_dir: str | Path | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else \
            ROOT / "cache" / "autotune"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._decisions_path = self.cache_dir / "decisions.json"

    def _cache_key(self, system: PhysicalSystem,
                   candidate_names: tuple[str, ...]) -> str:
        from hamiltonianir.serialization.hashing import hash_json_dict
        return hash_json_dict({
            "ir_fingerprint": system_fingerprint(system),
            "shapes": _shapes_of(system),
            "environment_id": environment_id(),
            "candidates": list(candidate_names),
            "gate_policy": GATE_POLICY["policy_id"],
        })

    def _load_decisions(self) -> dict:
        if self._decisions_path.exists():
            return json.loads(self._decisions_path.read_text())
        return {}

    def _save_decision(self, key: str, record: dict) -> None:
        decisions = self._load_decisions()
        decisions[key] = record
        self._decisions_path.write_text(
            json.dumps(decisions, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")

    # -- core --------------------------------------------------------------

    @staticmethod
    def _correctness_gate(candidate_fn, reference_report, positions,
                          lambdas) -> tuple[bool, dict]:
        try:
            out = candidate_fn(positions, lambdas)
            e_res = abs(float(out.total_energy)
                        - reference_report.total_energy) / \
                max(abs(reference_report.total_energy), 1.0)
            f_res = float(np.max(np.abs(out.forces - reference_report.forces))) \
                / max(float(np.max(np.abs(reference_report.forces))), 1.0)
        except Exception as exc:  # candidate blew up -> reject
            return False, {"error": f"{type(exc).__name__}: {exc}"}
        ok = (e_res < GATE_POLICY["energy_threshold"]
              and f_res < GATE_POLICY["force_threshold"])
        return ok, {"energy_residual": e_res, "force_residual": f_res}

    def _regate_cached(self, cached: dict, candidates: list[Candidate],
                       system: PhysicalSystem, reference, positions,
                       lambdas) -> dict | None:
        """Re-run the correctness gate for a cached choice. Returns
        {"status": "ok"|"rejected_by_gate", ...metrics}, or None when the
        cached choice cannot be rebuilt (treated as a miss)."""
        chosen = cached["chosen"]
        if cached.get("fallback_used") and \
                chosen == GATE_POLICY["fallback_backend"]:
            # the fallback IS the reference interpreter
            return {"status": "ok", "energy_residual": 0.0,
                    "force_residual": 0.0}
        cand = next((c for c in candidates if c.name == chosen), None)
        if cand is None or not cand.available():
            return None
        try:
            fn = cand.build(system)
        except Exception:
            return None
        ok, metrics = self._correctness_gate(fn, reference, positions,
                                             lambdas)
        return {"status": "ok" if ok else "rejected_by_gate", **metrics}

    @staticmethod
    def _time(candidate_fn, positions, lambdas, repeats: int,
              warmup: int) -> float:
        for _ in range(warmup):
            candidate_fn(positions, lambdas)
        samples = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            candidate_fn(positions, lambdas)
            samples.append(time.perf_counter() - t0)
        return float(statistics.median(samples))

    def tune(self, system: PhysicalSystem, positions, lambdas: dict[str, float],
             candidates: list[Candidate] | None = None, repeats: int = 10,
             warmup: int = 2) -> AutotuneDecision:
        candidates = candidates or default_candidates()
        names = tuple(c.name for c in candidates)
        key = self._cache_key(system, names)

        reference = NumPyReferenceInterpreter(system).evaluate(positions,
                                                               lambdas)
        cached = self._load_decisions().get(key)
        if cached is not None:
            # the cached gate verdict was earned at the positions/lambdas
            # of the tuning call; the key does not cover them, so the
            # chosen candidate is re-gated at the CURRENT state. A
            # failure invalidates the cached choice and re-tunes.
            regate = self._regate_cached(cached, candidates, system,
                                         reference, positions, lambdas)
            if regate is not None and regate["status"] == "ok":
                return AutotuneDecision(
                    chosen=cached["chosen"], cache_key=key, cache_hit=True,
                    fallback_used=cached["fallback_used"],
                    results=[*cached["candidates"],
                             {**regate, "name": cached["chosen"],
                              "status": "cache_hit_regated"}])
        results: list[dict] = []
        for cand in candidates:
            row: dict = {"name": cand.name}
            if not cand.available():
                row["status"] = "unavailable"
                results.append(row)
                continue
            try:
                fn = cand.build(system)
            except Exception as exc:
                row["status"] = "build_failed"
                row["error"] = f"{type(exc).__name__}: {exc}"
                results.append(row)
                continue
            ok, metrics = self._correctness_gate(fn, reference, positions,
                                                 lambdas)
            row.update(metrics)
            if not ok:
                row["status"] = "rejected_by_gate"
                results.append(row)
                continue
            row["status"] = "ok"
            row["median_s"] = self._time(fn, positions, lambdas, repeats,
                                         warmup)
            results.append(row)

        passing = [r for r in results if r.get("status") == "ok"]
        if passing:
            best = min(passing, key=lambda r: r["median_s"])
            chosen, fallback = best["name"], False
        else:
            chosen, fallback = GATE_POLICY["fallback_backend"], True
        decision = AutotuneDecision(chosen=chosen, cache_key=key,
                                    cache_hit=False, fallback_used=fallback,
                                    results=results)
        self._save_decision(key, decision.to_json_dict())
        return decision
