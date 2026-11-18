#!/usr/bin/env python3
"""Infrastructure-batch evidence: evidence/infra/ (deterministic).

  autotuner_report.json   decision over the default space + broken-candidate
                          rejection + cache-hit reproduction
  jax_cache_report.json   cache key fields, hit accounting, AOT availability
  mir_execution.json      graph-executed vs interpreter (bitwise) over cases
  oracle_crosscheck.json  shared-generator vs independent oracle residuals
  manifest.json           sha256 of the above
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter  # noqa: E402
from hamiltonianir.hir import PhysicalSystem, parse_doc  # noqa: E402
from hamiltonianir.mir import build_mir, execute_mir  # noqa: E402
from hamiltonianir.runtime.autotuner import (  # noqa: E402
    Autotuner,
    Candidate,
    default_candidates,
)
from tests.helpers import build_case  # noqa: E402
from tests.oracle import oracle_energy, oracle_forces_fd  # noqa: E402

OUT = ROOT / "evidence" / "infra"


def dump(name: str, obj: object) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")


def box_of(system):
    return np.asarray(system.boundary.box_nm) \
        if system.boundary.mode == "periodic" else None


def autotuner_report() -> dict:
    doc, pos, lam = build_case(5, 33, periodic=True, with_lambda=True)
    system = PhysicalSystem.from_doc(parse_doc(doc))

    def broken_build(system):
        def fn(positions, lambdas):
            rep = NumPyReferenceInterpreter(system).evaluate(positions,
                                                             lambdas)
            from hamiltonianir.backends.numpy_ref.report import EnergyReport
            return EnergyReport(terms=rep.terms,
                                total_energy=rep.total_energy * 2.0,
                                forces=-rep.forces, lambdas=lambdas)
        return fn

    broken = Candidate("broken_fast_probe", broken_build,
                       staticmethod(lambda: True))
    candidates = [broken] + default_candidates()
    cache_dir = OUT / "_autotune_cache"
    tuner = Autotuner(cache_dir=cache_dir)
    d1 = tuner.tune(system, pos, lam, candidates=candidates, repeats=8,
                    warmup=2)
    d2 = tuner.tune(system, pos, lam, candidates=candidates, repeats=8,
                    warmup=2)
    import shutil
    shutil.rmtree(cache_dir, ignore_errors=True)

    # Timing values are MEASUREMENTS, not evidence (nondeterministic at
    # sub-ms scale); they stay in the autotuner's own decision cache. The
    # evidence keeps the deterministic contract: gate rejections, decision
    # identity, cache reproduction.
    def strip_timing(results):
        return [{k: v for k, v in r.items()
                 if k not in ("median_s",)}
                for r in results]

    first = d1.to_json_dict()
    first["candidates"] = strip_timing(first["candidates"])
    return {
        "schema_version": "0.1",
        "gate_policy": "tolerance_policies/autotune_gate_v1.json",
        "note": "timing values are measurements (kept in "
                "cache/autotune/decisions.json), not evidence",
        "first_run": first,
        "second_run_cache_hit": d2.cache_hit,
        "decision_reproducible": d1.chosen == d2.chosen,
        "broken_candidate_rejected": any(
            r["name"] == "broken_fast_probe"
            and r.get("status") == "rejected_by_gate"
            for r in d1.results),
    }


def jax_cache_report() -> dict:
    try:
        import jax
    except ImportError:
        return {"schema_version": "0.1", "available": False}
    jax.config.update("jax_enable_x64", True)
    from hamiltonianir.backends.jax import JAXBackend, JAXCompileCache
    from hamiltonianir.backends.jax import cache as jax_cache_module
    jax_cache_module.reset_process_cache()  # isolate from autotuner runs

    doc, pos, lam = build_case(5, 33, periodic=True, with_lambda=True)
    system = PhysicalSystem.from_doc(parse_doc(doc))
    cache_dir = OUT / "_jax_cache"
    cache = JAXCompileCache(cache_dir=cache_dir)
    backend = JAXBackend(system)
    backend.total_energy_jit(pos, lam, cache=cache)   # compile
    backend.total_energy_jit(pos, {"q": 0.8}, cache=cache)  # traced lambda
    backend2 = JAXBackend(system)
    backend2.total_energy_jit(pos, lam, cache=cache)  # fresh instance
    entries = [json.loads(p.read_text())
               for p in cache_dir.iterdir() if p.name.endswith(".json")]
    import shutil
    shutil.rmtree(cache_dir, ignore_errors=True)
    ref = NumPyReferenceInterpreter(system).evaluate(pos, lam)
    return {
        "schema_version": "0.1", "available": True,
        "jax_version": jax.__version__,
        "key_fields_present": all(
            k in entries[0] for k in
            ("ir_fingerprint", "pass_config", "backend", "environment_id",
             "precision", "shapes")),
        "aot_serialization_available": entries[0]["aot_serialization"],
        "compilations": entries[0]["compilations"],
        "process_hits": entries[0].get("process_hits", 0),
        "jit_energy_matches_reference":
            abs(backend.total_energy_jit(pos, lam) - ref.total_energy)
            < 1e-9,
    }


def mir_execution_report() -> dict:
    rows = []
    for n, seed, periodic, with_lam in ((3, 11, True, True),
                                        (5, 33, True, True),
                                        (4, 42, False, False),
                                        (6, 99, True, False)):
        doc, pos, lam = build_case(n, seed, periodic, with_lam)
        system = PhysicalSystem.from_doc(parse_doc(doc))
        ref = NumPyReferenceInterpreter(system).evaluate(pos, lam)
        out = execute_mir(build_mir(system), pos, box_of(system),
                          np.asarray(system.particles.charges_e), lam)
        rows.append({
            "case": f"random_{n}_{seed}_{periodic}_{with_lam}",
            "energy_bitwise_equal": out.total_energy == ref.total_energy,
            "forces_bitwise_equal":
                bool(np.array_equal(out.forces, ref.forces)),
            "term_order_equal":
                [t.name for t in out.terms] == [t.name for t in ref.terms],
        })
    return {"schema_version": "0.1", "note": "graph completeness check: "
            "MIR executed without the HIR system object; kernels shared "
            "with the reference (wiring completeness, not physics "
            "independence)", "cases": rows,
            "all_pass": all(r["energy_bitwise_equal"]
                            and r["forces_bitwise_equal"]
                            and r["term_order_equal"] for r in rows)}


def oracle_crosscheck_report() -> dict:
    rows = []
    for n, seed, periodic, with_lam in ((2, 0, True, False),
                                        (4, 42, False, False),
                                        (5, 33, True, True),
                                        (6, 99, True, False),
                                        (6, 7, False, True)):
        doc, pos, lam = build_case(n, seed, periodic, with_lam)
        system = PhysicalSystem.from_doc(parse_doc(doc))
        ref = NumPyReferenceInterpreter(system).evaluate(pos, lam)
        expected = oracle_energy(doc, pos, lam)
        fd = oracle_forces_fd(doc, pos, lam)
        e_res = abs(ref.total_energy - expected) / max(abs(expected), 1.0)
        f_res = float(np.max(np.abs(fd - ref.forces))) / \
            max(float(np.max(np.abs(ref.forces))), 1.0)
        rows.append({"case": f"random_{n}_{seed}_{periodic}_{with_lam}",
                     "energy_residual": e_res, "force_fd_residual": f_res,
                     "pass": e_res < 1e-12 and f_res < 1e-6})
    from hamiltonianir.validation.fuzzing.generator import fuzz_case_doc
    fuzz_rows = []
    for seed in (3, 17, 91):
        doc, pos, lam = fuzz_case_doc(seed)
        system = PhysicalSystem.from_doc(parse_doc(doc))
        ref = NumPyReferenceInterpreter(system).evaluate(pos, lam)
        expected = oracle_energy(doc, pos, lam)
        e_res = abs(ref.total_energy - expected) / max(abs(expected), 1.0)
        fuzz_rows.append({"seed": seed, "energy_residual": e_res,
                          "pass": e_res < 1e-12})
    return {"schema_version": "0.1", "note": "tests/oracle.py has no "
            "imports from the package under test; anchors the shared "
            "generator against same-source-same-error",
            "helper_cases": rows, "fuzz_cases": fuzz_rows,
            "all_pass": all(r["pass"] for r in rows + fuzz_rows)}


def main() -> int:
    dump("autotuner_report.json", autotuner_report())
    dump("jax_cache_report.json", jax_cache_report())
    dump("mir_execution.json", mir_execution_report())
    dump("oracle_crosscheck.json", oracle_crosscheck_report())

    proc = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"],
                          cwd=ROOT, capture_output=True, text=True)
    import re
    m = re.search(r"(\d+) passed", proc.stdout)
    f = re.search(r"(\d+) failed", proc.stdout)

    manifest = {"files": {}}
    for p in sorted(OUT.glob("*.json")):
        if p.name == "manifest.json":
            continue
        manifest["files"][p.name] = \
            hashlib.sha256(p.read_bytes()).hexdigest()
    dump("manifest.json", manifest)

    print(f"pytest: {m.group(1) if m else 0} passed, "
          f"{f.group(1) if f else 0} failed (exit {proc.returncode})")
    for name in ("autotuner_report", "jax_cache_report", "mir_execution",
                 "oracle_crosscheck"):
        payload = json.loads((OUT / f"{name}.json").read_text())
        flag = ("decision_reproducible" if name == "autotuner_report"
                else "all_pass" if name != "jax_cache_report"
                else "key_fields_present")
        print(f"  {name}: {payload.get(flag)}")
    return 0 if proc.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
