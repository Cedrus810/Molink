#!/usr/bin/env python3
"""Generate M1–M4 evidence packages under evidence/ (batch: m1-m4).

Deterministic by construction. Contents:

evidence/m1/  parity_report.json   OpenMM vs NumPy over the full case matrix
              capability_matrix.json  operator x backend support + refusals
evidence/m2/  fuzz_campaign.json   100-seed campaign summary
              defect_suite.json    annotated defect library results
              reduction_demo.json  one end-to-end delta-debug reduction
evidence/m3/  mir_graph.json       MIR of the demo system
              pass_provenance.json full provenance blocks for all passes
evidence/m4/  jax_parity_report.json  JAX vs NumPy + autograd residuals
evidence/summary.json             milestone roll-up (sha256-anchored)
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
from hamiltonianir.mir import build_mir  # noqa: E402
from hamiltonianir.passes import default_registry  # noqa: E402
from hamiltonianir.validation.fuzzing import run_fuzz_campaign  # noqa: E402
from hamiltonianir.validation.fuzzing.defects import run_full_defect_suite  # noqa: E402
from hamiltonianir.validation.reducer import (  # noqa: E402
    ReductionCase,
    reduced_case_to_json,
    reduce_case,
)
from tests.helpers import build_case  # noqa: E402

EVIDENCE = ROOT / "evidence"
DEMO = ROOT / "examples" / "m0_demo.json"


def dump(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def parity_matrix() -> list[dict]:
    """Shared case matrix for M1 and M4 parity reports."""
    cases = []
    doc = parse_doc(json.loads(DEMO.read_text()))
    pos = np.asarray(json.loads(
        (ROOT / "examples/m0_demo_positions.json").read_text()))
    for tag, lam in (("pbc", {"q": 0.5}), ("lam0", {"q": 0.0}),
                     ("lam1", {"q": 1.0})):
        cases.append((f"m0_demo_{tag}", doc, pos, lam))
    cluster = np.array([
        [0.31, 0.42, 0.35], [0.68, 0.30, 0.28], [0.41, 0.71, 0.61],
        [0.83, 0.68, 0.91], [0.17, 0.83, 0.87], [0.90, 0.25, 0.60],
        [0.55, 0.50, 0.95], [0.23, 0.15, 0.72]])
    from hamiltonianir.hir import doc_from_yaml
    for name, p, lam in (("harmonic_diatomic",
                          np.array([[0.0, 0, 0], [0.18, 0, 0]]), {}),
                         ("lj_dimer",
                          np.array([[0.0, 0, 0], [0.4, 0, 0]]), {}),
                         ("lj_cluster_lambda", cluster, {"q": 0.5})):
        cases.append((name, doc_from_yaml(
            (ROOT / "tests/corpus" / f"{name}.yaml").read_text()), p, lam))
    for n, seed, periodic, with_lam in ((2, 0, True, False),
                                        (3, 11, True, True),
                                        (5, 5, False, False),
                                        (6, 99, True, False)):
        d, p, lam = build_case(n, seed, periodic, with_lam)
        cases.append((f"random_{n}_{seed}_{periodic}_{with_lam}",
                      parse_doc(d), p, lam))
    return cases


def residuals(ref, other):
    worst_e = worst_f = 0.0
    per_term = {}
    for r, o in zip(ref.terms, other.terms):
        e = abs(r.energy - o.energy) / max(abs(r.energy), 1.0)
        f = float(np.max(np.abs(r.forces - o.forces))) / \
            max(float(np.max(np.abs(r.forces))), 1.0)
        if r.dudlambda is not None:
            e = max(e, abs(r.dudlambda - o.dudlambda) /
                    max(abs(r.dudlambda), 1.0))
        per_term[r.name] = {"energy": e, "force": f}
        worst_e = max(worst_e, e)
        worst_f = max(worst_f, f)
    return worst_e, worst_f, per_term


def m1_report() -> dict:
    from hamiltonianir.backends.openmm import OpenMMBackend
    rows = []
    for name, doc, pos, lam in parity_matrix():
        system = PhysicalSystem.from_doc(doc)
        ref = NumPyReferenceInterpreter(system).evaluate(pos, lam)
        omm = OpenMMBackend(system).evaluate(pos, lam)
        we, wf, per = residuals(ref, omm)
        rows.append({"case": name, "worst_energy_residual": we,
                     "worst_force_residual": wf, "per_term": per,
                     "pass": we < 1e-10 and wf < 1e-10})
    return {"schema_version": "0.1", "policy": "tolerance_policies/"
            "m1_parity_v1.json", "backend": "openmm 8.5.2 CPU, "
            "CustomBondForce pairwise adapter (ADR-002)", "cases": rows}


def m1_capability_matrix() -> dict:
    matrix = {
        "harmonic_bond": {"numpy_ref": "full", "openmm": "full",
                          "jax": "full"},
        "lennard_jones": {"numpy_ref": "full (no cutoff)",
                          "openmm": "full (no cutoff, pairwise CustomBondForce)",
                          "jax": "full (no cutoff)"},
        "coulomb_direct": {"numpy_ref": "full (direct, no PME)",
                           "openmm": "full (direct, no PME)",
                           "jax": "full (direct, no PME)"},
        "linear_lambda": {"numpy_ref": "full", "openmm": "full (endpoint mix)",
                          "jax": "full (endpoint mix)"},
        "vacuum": {"numpy_ref": "full", "openmm": "full", "jax": "full"},
        "orthorhombic_min_image_pbc": {
            "numpy_ref": "full",
            "openmm": "full (usesPBC per-pair)",
            "jax": "full (round() min-image)"},
        "angles/dihedrals": "not supported anywhere (HI-CAP-001 at doc load)",
        "cutoffs/switch/PME/1-4 scaling": "not supported (HI-CAP-001/003/004)",
        "softcore lambda": "not supported (HI-CAP-002)",
        "triclinic cells": "not supported (HI-SEM-001)",
    }
    refusal_codes = {"numpy_ref": None, "openmm": "HI-CAP-003",
                     "jax": "HI-CAP-004", "doc_load": "HI-CAP-001"}
    return {"schema_version": "0.1", "matrix": matrix,
            "refusal_error_codes": refusal_codes}


def m2_reports() -> dict:
    campaign = run_fuzz_campaign(range(100))
    defect_suite = run_full_defect_suite()

    # end-to-end reduction demo
    doc, pos, lam = build_case(6, 42, periodic=True, with_lambda=True)
    case = ReductionCase(doc=doc, positions=pos, lambdas=lam,
                         inject_defect="sign_flip:bonds",
                         expected_rules=("force_gradient_consistency",))
    reduced = reduce_case(case)
    reduction = reduced_case_to_json(reduced)
    return {
        "fuzz_campaign": {
            "schema_version": "0.1", "seeds": "range(100)",
            "cases": campaign["cases"], "all_pass": campaign["all_pass"],
            "findings": campaign["findings"], "skipped": campaign["skipped"],
        },
        "defect_suite": {"schema_version": "0.1", **defect_suite},
        "reduction_demo": {"schema_version": "0.1", **reduction},
    }


def m3_reports() -> dict:
    doc = parse_doc(json.loads(DEMO.read_text()))
    system = PhysicalSystem.from_doc(doc)
    pos = np.asarray(json.loads(
        (ROOT / "examples/m0_demo_positions.json").read_text()))
    mir = build_mir(system)
    reg = default_registry()
    results = reg.run_pipeline(system, pos, {"q": 0.5})
    return {
        "mir_graph": {"schema_version": "0.1",
                      "system": "m0_demo_water_plus_lj",
                      **mir.to_json_dict()},
        "pass_provenance": {
            "schema_version": "0.1",
            "passes": [r.provenance() for r in results],
        },
    }


def m4_report() -> dict:
    import jax
    jax.config.update("jax_enable_x64", True)
    from hamiltonianir.backends.jax import JAXBackend
    rows = []
    for name, doc, pos, lam in parity_matrix():
        system = PhysicalSystem.from_doc(doc)
        ref = NumPyReferenceInterpreter(system).evaluate(pos, lam)
        out = JAXBackend(system).evaluate(pos, lam)
        we, wf, per = residuals(ref, out)
        rows.append({"case": name, "worst_energy_residual": we,
                     "worst_force_residual": wf, "per_term": per,
                     "pass": we < 1e-9 and wf < 1e-9})
    # autograd consistency on a subset
    ag_rows = []
    for n, seed, periodic, with_lam in ((3, 11, True, True),
                                        (5, 33, True, True),
                                        (4, 42, False, False)):
        d, p, lam = build_case(n, seed, periodic, with_lam)
        system = PhysicalSystem.from_doc(parse_doc(d))
        ref = NumPyReferenceInterpreter(system).evaluate(p, lam)
        backend = JAXBackend(system)

        def energy_of(q):
            total = 0.0
            for entry in backend._static:
                b = entry["bound"]
                if b.lambda_name is None:
                    params = entry["variants"][0][1]
                    qq = params.get("qq") if \
                        b.operator == "coulomb_direct" else None
                    e, _ = backend._term_energies_forces(q, entry, params,
                                                         qq=qq)
                else:
                    t = float(lam[b.lambda_name])
                    pa, pb = entry["variants"][0][1], entry["variants"][1][1]
                    is_coul = b.operator == "coulomb_direct"
                    ua, _ = backend._term_energies_forces(
                        q, entry, pa, qq=pa.get("qq") if is_coul else None)
                    ub, _ = backend._term_energies_forces(
                        q, entry, pb, qq=pb.get("qq") if is_coul else None)
                    e = (1 - t) * ua + t * ub
                total = total + e
            return total

        grad = jax.grad(energy_of)(np.asarray(p))
        res = float(np.max(np.abs(ref.forces + np.asarray(grad)))) / \
            max(float(np.max(np.abs(ref.forces))), 1.0)
        ag_rows.append({"case": f"autograd_{n}_{seed}", "residual": res,
                        "pass": res < 1e-8})
    return {"schema_version": "0.1", "policy":
            "tolerance_policies/m4_parity_v1.json",
            "backend": f"jax {__import__('jax').__version__} CPU x64",
            "cases": rows, "autograd": ag_rows}


def main() -> int:
    dump(EVIDENCE / "m1" / "parity_report.json", m1_report())
    dump(EVIDENCE / "m1" / "capability_matrix.json", m1_capability_matrix())
    for name, payload in m2_reports().items():
        dump(EVIDENCE / "m2" / f"{name}.json", payload)
    for name, payload in m3_reports().items():
        dump(EVIDENCE / "m3" / f"{name}.json", payload)
    dump(EVIDENCE / "m4" / "jax_parity_report.json", m4_report())

    # pytest totals for the summary
    proc = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"],
                          cwd=ROOT, capture_output=True, text=True)
    import re
    m = re.search(r"(\d+) passed", proc.stdout)
    f = re.search(r"(\d+) failed", proc.stdout)

    m1 = json.loads((EVIDENCE / "m1/parity_report.json").read_text())
    m4 = json.loads((EVIDENCE / "m4/jax_parity_report.json").read_text())
    m2f = json.loads((EVIDENCE / "m2/fuzz_campaign.json").read_text())
    m2d = json.loads((EVIDENCE / "m2/defect_suite.json").read_text())

    summary = {
        "schema_version": "0.1",
        "m0": "evidence/m0/ (see M0 gate report)",
        "m1_openmm_parity": {
            "cases": len(m1["cases"]),
            "all_pass": all(c["pass"] for c in m1["cases"]),
            "worst_energy": max(c["worst_energy_residual"]
                                for c in m1["cases"]),
            "worst_force": max(c["worst_force_residual"]
                               for c in m1["cases"]),
        },
        "m2_validation_engine": {
            "fuzz_cases": m2f["cases"], "fuzz_findings": len(m2f["findings"]),
            "defects_claimed": m2d["summary"]["claimable_in_m0"],
            "defects_detected": m2d["summary"]["detected"],
            "clean_false_positives":
                m2d["summary"]["false_positives_on_clean"],
        },
        "m3_mir_passes": "evidence/m3/{mir_graph,pass_provenance}.json",
        "m4_jax": {
            "cases": len(m4["cases"]),
            "all_pass": all(c["pass"] for c in m4["cases"]),
            "autograd_all_pass": all(a["pass"] for a in m4["autograd"]),
        },
        "pytest": {"passed": int(m.group(1)) if m else 0,
                   "failed": int(f.group(1)) if f else 0,
                   "exit_code": proc.returncode},
        "file_hashes": {},
    }
    for p in sorted(EVIDENCE.rglob("*.json")):
        # anchor only this generator's scope (m0 snapshot + m1..m4);
        # infra/ has its own manifest and must not couple orders
        if p.name in ("manifest.json", "summary.json"):
            continue
        rel = str(p.relative_to(EVIDENCE))
        if not (rel.startswith("m0") or rel.startswith(("m1/", "m2/",
                                                        "m3/", "m4/"))):
            continue
        summary["file_hashes"][rel] = \
            hashlib.sha256(p.read_bytes()).hexdigest()
    dump(EVIDENCE / "summary.json", summary)

    print(f"M1: {summary['m1_openmm_parity']['cases']} cases, "
          f"all_pass={summary['m1_openmm_parity']['all_pass']}")
    print(f"M2: fuzz {m2f['all_pass']}/{m2f['cases']} pass, "
          f"defects {m2d['summary']['detected']}/"
          f"{m2d['summary']['claimable_in_m0']}, "
          f"FP={summary['m2_validation_engine']['clean_false_positives']}")
    print(f"M4: {summary['m4_jax']['cases']} cases, "
          f"all_pass={summary['m4_jax']['all_pass']}, "
          f"autograd={summary['m4_jax']['autograd_all_pass']}")
    print(f"pytest: {summary['pytest']['passed']} passed, "
          f"{summary['pytest']['failed']} failed")
    return 0 if summary["pytest"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
