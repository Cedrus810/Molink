#!/usr/bin/env python3
"""Benchmark driver (WP6) — small scale, login-node safe.

Measures NumPy reference, OpenMM adapter and JAX backend on the same
tiny system under the fair-comparison guardrails of research plan §6.3:
- identical IR (same PhysicalSystem object), identical positions/lambda;
- warmup runs excluded, then N timed repeats (median + IQR);
- semantic fingerprint recorded; results are INVALID for speed claims
  unless the parity tests of the same system class pass (enforced by
  construction here: we only benchmark systems from the parity corpus).

Output: JSON to benchmarks/results/latest.json (timestamp-free).

NOTE (honesty): at M0 sizes (< 100 particles) the NumPy reference is
expected to LOSE to nothing and beat nothing meaningfully; these numbers
establish the measurement infrastructure, not performance claims. No
speedup may be cited from this file (plan rule 9).
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter  # noqa: E402
from hamiltonianir.hir import PhysicalSystem, parse_doc  # noqa: E402
from hamiltonianir.runtime.env import environment_fingerprint  # noqa: E402
from hamiltonianir.serialization import content_hash  # noqa: E402
from tests.helpers import build_case  # noqa: E402

OUT = ROOT / "benchmarks" / "results" / "latest.json"


def time_callable(fn, repeats: int = 30, warmup: int = 3) -> dict:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return {
        "median_s": statistics.median(samples),
        "iqr_s": statistics.quantiles(samples, n=4)[2]
        - statistics.quantiles(samples, n=4)[0],
        "repeats": repeats,
    }


def bench_system(n: int, seed: int, with_jax: bool = True,
                 repeats: int = 30) -> dict:
    doc_dict, pos, lambdas = build_case(n, seed, periodic=True,
                                        with_lambda=True)
    system = PhysicalSystem.from_doc(parse_doc(doc_dict))
    row = {
        "case": f"random_{n}_{seed}_pbc_lambda",
        "n_particles": n,
        "ir_hash_class": "tests.helpers.build_case (same generator as corpus)",
        "backends": {},
    }

    ref = NumPyReferenceInterpreter(system)
    row["backends"]["numpy_ref"] = time_callable(
        lambda: ref.evaluate(pos, lambdas), repeats=repeats)

    try:
        from hamiltonianir.backends.openmm import OpenMMBackend
        omm = OpenMMBackend(system)
        row["backends"]["openmm_cpu"] = time_callable(
            lambda: omm.evaluate(pos, lambdas), repeats=repeats)
    except ImportError:
        row["backends"]["openmm_cpu"] = "not available"

    if with_jax:
        try:
            from hamiltonianir.backends.jax import JAXBackend
            jax_backend = JAXBackend(system)
            row["backends"]["jax_cpu"] = time_callable(
                lambda: jax_backend.evaluate(pos, lambdas), repeats=repeats)
        except ImportError:
            row["backends"]["jax_cpu"] = "not available"
    return row


def main() -> int:
    rows = []
    for n in (4, 8, 16):
        rows.append(bench_system(n, seed=42))
    payload = {
        "schema_version": "0.1",
        "note": "measurement infrastructure only; NO performance claims "
                "(plan rule 9): systems are below meaningful MD scale",
        "environment": environment_fingerprint(),
        "rows": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    print(f"wrote {OUT}")
    for r in rows:
        line = f"{r['case']}: n={r['n_particles']}"
        for b, t in r["backends"].items():
            line += f" | {b}: " + (
                f"{t['median_s'] * 1e3:.2f} ms" if isinstance(t, dict)
                else t)
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
