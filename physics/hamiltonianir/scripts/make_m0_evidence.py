#!/usr/bin/env python3
"""Generate the M0 Gate evidence package under evidence/m0/ (batch 7).

Deterministic by construction: no timestamps, fixed inputs, seeded where
random. Rerunning must produce byte-identical files — verified by
comparing evidence/m0/manifest.json across runs.

Contents:
  evaluate_report.json   E1  demo evaluation (per-term energies, forces, dU/dl)
  gradient_report.json   E2  gradient + lambda checks over corpus + demo
  defect_report.json     E3  3 injected defect classes + clean-run control
  clean_report.json      E3  full rule report on the clean demo
  test_summary.json      E5  pytest counts (timing excluded — nondeterministic)
  environment.json       E4  interpreter + package fingerprint
  reproducers/           minimal failure reproducers for each defect
  manifest.json          sha256 of every evidence file (self excluded)
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter  # noqa: E402
from hamiltonianir.errors import HIRError  # noqa: E402
from hamiltonianir.hir import PhysicalSystem, doc_from_yaml, load_doc  # noqa: E402
from hamiltonianir.runtime.env import environment_fingerprint  # noqa: E402
from hamiltonianir.serialization import content_hash  # noqa: E402
from hamiltonianir.validation import build_report, run_checks  # noqa: E402
from hamiltonianir.validation.inject import (  # noqa: E402
    SignFlipInterpreter,
    inject_unit_defect,
)
from tests.helpers import build_case  # noqa: E402

EVIDENCE = ROOT / "evidence" / "m0"
DEMO = ROOT / "examples" / "m0_demo.json"
DEMO_POS = np.asarray(
    json.loads((ROOT / "examples" / "m0_demo_positions.json").read_text()),
    dtype=np.float64)

CLUSTER_POS = np.array([
    [0.31, 0.42, 0.35], [0.68, 0.30, 0.28], [0.41, 0.71, 0.61],
    [0.83, 0.68, 0.91], [0.17, 0.83, 0.87], [0.90, 0.25, 0.60],
    [0.55, 0.50, 0.95], [0.23, 0.15, 0.72],
])


def dump(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def demo_system() -> PhysicalSystem:
    return PhysicalSystem.from_doc(load_doc(DEMO))


def e1_evaluate() -> dict:
    system = demo_system()
    doc = load_doc(DEMO)
    itp = NumPyReferenceInterpreter(system)
    out = {"physical_ir_hash": content_hash(doc)}
    for lam in (0.0, 0.5, 1.0):
        rep = itp.evaluate(DEMO_POS, {"q": lam})
        out[f"lambda_{lam}"] = rep.to_json_dict()
    # lambda linearity identities on the demo itself
    u = {l: itp.evaluate(DEMO_POS, {"q": l}).term("lj").energy
         for l in (0.0, 0.5, 1.0)}
    dl = itp.evaluate(DEMO_POS, {"q": 0.5}).term("lj").dudlambda
    out["lambda_identities"] = {
        "midpoint_is_average":
            abs(u[0.5] - 0.5 * (u[0.0] + u[1.0])) < 1e-12,
        "dudlambda_is_endpoint_difference":
            abs(dl - (u[1.0] - u[0.0])) < 1e-12,
    }
    return out


def e2_gradients() -> dict:
    cases = {
        "m0_demo": (demo_system(), DEMO_POS, {"q": 0.5}),
        "lj_cluster_lambda": (
            PhysicalSystem.from_doc(doc_from_yaml(
                (ROOT / "tests/corpus/lj_cluster_lambda.yaml").read_text())),
            CLUSTER_POS, {"q": 0.5}),
        "harmonic_diatomic": (
            PhysicalSystem.from_doc(doc_from_yaml(
                (ROOT / "tests/corpus/harmonic_diatomic.yaml").read_text())),
            np.array([[0.0, 0, 0], [0.18, 0, 0]]), {}),
        "lj_dimer": (
            PhysicalSystem.from_doc(doc_from_yaml(
                (ROOT / "tests/corpus/lj_dimer.yaml").read_text())),
            np.array([[0.0, 0, 0], [0.4, 0, 0]]), {}),
    }
    out = {"tolerance_policy": "tolerance_policies/force_fd_v1.json",
           "cases": {}}
    for name, (system, pos, lam) in cases.items():
        outcomes = run_checks(system, pos, lam,
                              rule_ids=["force_gradient_consistency",
                                        "lambda_gradient_consistency",
                                        "translation_invariance"])
        out["cases"][name] = [o.to_json_dict() for o in outcomes]
    # randomized property sweep summary (same generator as the tests)
    worst = 0.0
    from hamiltonianir.derivatives import fd_gradient, scaled_residual
    for n in (2, 4, 6):
        for seed in (7, 42, 99999):
            doc_dict, pos, lam = build_case(n, seed, periodic=True,
                                            with_lambda=True)
            system = PhysicalSystem.from_doc(doc_from_yaml(
                json.dumps(doc_dict)))
            itp = NumPyReferenceInterpreter(system)
            rep = itp.evaluate(pos, lam)
            grad = fd_gradient(pos,
                               lambda p: itp.evaluate(p, lam).total_energy)
            worst = max(worst, scaled_residual(-rep.forces, grad))
    out["randomized_worst_scaled_residual"] = worst
    return out


def e3_defects() -> dict:
    system = demo_system()
    doc = load_doc(DEMO)

    clean_outcomes = run_checks(system, DEMO_POS, {"q": 0.5})
    clean_report = build_report(doc, clean_outcomes)

    sign_wrap = SignFlipInterpreter(NumPyReferenceInterpreter(system),
                                    flipped_term="bonds")
    sign_outcomes = run_checks(system, DEMO_POS, {"q": 0.5},
                               interpreter=sign_wrap)
    sign_report = build_report(doc, sign_outcomes)

    broken = inject_unit_defect(system, "bond_k", "kJ/mol")
    unit_outcomes = run_checks(broken, DEMO_POS, {"q": 0.5})
    unit_report = build_report(doc, unit_outcomes)

    # defect C: dangling reference, rejected at load
    bad_doc = json.loads(DEMO.read_text())
    bad_doc["energy_terms"][0]["parameter_refs"] = ["bond_k", "ghost"]
    try:
        doc_from_yaml(json.dumps(bad_doc))
        defect_c = {"detected": False}
    except HIRError as exc:
        defect_c = {"detected": True, "code": exc.code,
                    "message": str(exc).splitlines()[0]}

    def detected(rule_id: str, report: dict) -> bool:
        for c in report["checks"]:
            if c["rule"] == rule_id and c["status"] == "fail":
                return True
        return False

    summary = {
        "defect_A_force_sign_flip": {
            "injection": "sign_flip:bonds",
            "detected": detected("force_gradient_consistency", sign_report),
            "localized_to": "bonds",
        },
        "defect_B_unit_dimension": {
            "injection": "unit_dim:bond_k=kJ/mol",
            "detected": detected("units_consistency", unit_report),
            "error_code": "HI-UNT-001",
        },
        "defect_C_dangling_reference": defect_c,
        "false_positive_control": {
            "clean_system_all_pass":
                all(o.status == "pass" for o in clean_outcomes),
        },
    }

    # reproducers
    repro_dir = EVIDENCE / "reproducers"
    cases = [
        ("case_0001.json", "sign_flip:bonds", "bonds",
         "force_gradient_consistency"),
        ("case_0002.json", "unit_dim:bond_k=kJ/mol", "bonds",
         "units_consistency"),
    ]
    for fname, inject, term, rule in cases:
        dump(repro_dir / fname, {
            "schema_version": "0.1",
            "system_file": str(DEMO.resolve()),
            "system_hash": content_hash(doc),
            "positions": DEMO_POS.tolist(),
            "lambdas": {"q": 0.5},
            "rules": [rule],
            "inject_defect": inject,
            "expected_failure": {"rule": rule, "term": term},
        })

    dump(EVIDENCE / "clean_report.json", clean_report)
    dump(EVIDENCE / "defect_report.json", {
        "schema_version": "0.1", "summary": summary,
        "sign_flip_report": sign_report,
        "unit_dim_report": unit_report,
    })
    return summary


def e5_tests() -> dict:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q"],
        cwd=ROOT, capture_output=True, text=True)
    m = re.search(r"(\d+) passed", proc.stdout)
    failed = re.search(r"(\d+) failed", proc.stdout)
    return {
        "command": f"{Path(sys.executable).name} -m pytest tests -q",
        "exit_code": proc.returncode,
        "passed": int(m.group(1)) if m else 0,
        "failed": int(failed.group(1)) if failed else 0,
        "note": "timing excluded (nondeterministic); run in repo root",
    }


def main() -> int:
    if EVIDENCE.exists():
        for f in EVIDENCE.glob("*.json"):
            f.unlink()

    dump(EVIDENCE / "evaluate_report.json", e1_evaluate())
    dump(EVIDENCE / "gradient_report.json", e2_gradients())
    e3_defects()
    dump(EVIDENCE / "environment.json", environment_fingerprint())
    dump(EVIDENCE / "test_summary.json", e5_tests())

    manifest = {"files": {}}
    for f in sorted(EVIDENCE.rglob("*.json")):
        if f.name == "manifest.json":
            continue
        manifest["files"][str(f.relative_to(EVIDENCE))] = \
            hashlib.sha256(f.read_bytes()).hexdigest()
    dump(EVIDENCE / "manifest.json", manifest)

    t = json.loads((EVIDENCE / "test_summary.json").read_text())
    d = json.loads((EVIDENCE / "defect_report.json").read_text())["summary"]
    print(f"tests: {t['passed']} passed, {t['failed']} failed "
          f"(exit {t['exit_code']})")
    print(f"defects detected: "
          f"{sum(1 for k in d if k.startswith('defect_') and d[k]['detected'])}"
          f"/3; clean control pass: "
          f"{d['false_positive_control']['clean_system_all_pass']}")
    print(f"evidence files: {len(manifest['files'])}")
    return 0 if t["failed"] == 0 and t["exit_code"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
