"""Lightweight profiler (WP6, M0-scale).

Per-term wall-clock timing of a single evaluate() call, mapped to MIR
node names (kernel duration per term + driver overhead). No GPU, no
external profiler dependencies — time.perf_counter around each kernel.
Budget: login-node friendly; callers decide iteration counts.

This measures OUR code only. Cross-backend comparisons additionally
require the fair-protocol guardrails of the research plan §6.3 (semantic
fingerprint match, warmup/JIT accounting, repeated runs with error
bars) — enforced in benchmarks/run_benchmarks.py.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.backends.numpy_ref.kernels import evaluate_bound_term
from hamiltonianir.hir.core import PhysicalSystem
from hamiltonianir.mir import build_mir


@dataclass
class ProfileResult:
    backend: str
    n_particles: int
    n_repeats: int
    total_seconds: float
    per_term_seconds: dict[str, float] = field(default_factory=dict)
    driver_overhead_seconds: float = 0.0
    mir_nodes: dict = field(default_factory=dict)

    def to_json_dict(self) -> dict:
        return {
            "backend": self.backend,
            "n_particles": self.n_particles,
            "n_repeats": self.n_repeats,
            "total_seconds": self.total_seconds,
            "seconds_per_eval": self.total_seconds / self.n_repeats,
            "per_term_seconds": self.per_term_seconds,
            "driver_overhead_seconds": self.driver_overhead_seconds,
            "mir_nodes": self.mir_nodes,
        }


class ReferenceProfiler:
    """Times each term kernel inside the NumPy reference evaluator."""

    backend_name = "numpy_ref"

    def __init__(self, system: PhysicalSystem):
        self.system = system
        self.interpreter = NumPyReferenceInterpreter(system)
        self.mir = build_mir(system)

    def profile(self, positions, lambdas: dict[str, float] | None = None,
                repeats: int = 30) -> ProfileResult:
        itp = self.interpreter
        box = itp._box
        charges = itp._charges
        pos = itp._validate_positions(positions)
        lambdas = dict(lambdas) if lambdas else {}
        term_times: dict[str, float] = {}

        # warmup
        itp.evaluate(pos, lambdas)

        total = 0.0
        for _ in range(repeats):
            for bound in itp._terms:
                if bound.lambda_name is None:
                    t0 = time.perf_counter()
                    evaluate_bound_term(bound, pos, box, charges)
                    term_times[bound.term_name] = \
                        term_times.get(bound.term_name, 0.0) + \
                        (time.perf_counter() - t0)
                else:
                    t_val = itp._lambda_value(bound.lambda_name, lambdas)
                    from dataclasses import replace
                    for endpoint in (bound.params_a, bound.params_b):
                        t0 = time.perf_counter()
                        evaluate_bound_term(replace(bound, params=endpoint),
                                            pos, box, charges)
                        term_times[bound.term_name] = \
                            term_times.get(bound.term_name, 0.0) + \
                            (time.perf_counter() - t0) / 2.0
                    _ = t_val
            t0 = time.perf_counter()
            itp.evaluate(pos, lambdas)
            total += time.perf_counter() - t0
        overhead = max(total - sum(term_times.values()), 0.0) / repeats
        per_term = {k: v / repeats for k, v in term_times.items()}
        return ProfileResult(
            backend=self.backend_name, n_particles=len(self.system.particles),
            n_repeats=repeats, total_seconds=total / repeats,
            per_term_seconds=per_term, driver_overhead_seconds=overhead,
            mir_nodes=self.mir.to_json_dict())
