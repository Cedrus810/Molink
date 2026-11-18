"""Independent acceptance probes. Does not modify implementation or old evidence.

Run from the project root with the documented openmm_dev interpreter.
Observed failures are recorded as findings; the script is an audit, not a fix.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
OUT = Path(__file__).resolve().parent
os.environ.setdefault("JAX_PLATFORMS", "cpu")
results = {}


def record(name, fn):
    try:
        results[name] = fn()
    except Exception as exc:
        results[name] = {"exception": type(exc).__name__, "message": str(exc)}
    (OUT / "probe_results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True, default=str) + "\n")
    print(name, json.dumps(results[name], default=str), flush=True)


def integrity():
    checks = {}
    for file, base, field in (
        ("evidence/summary.json", "evidence", "file_hashes"),
        ("evidence/m0/manifest.json", "evidence/m0", "files"),
        ("evidence/infra/manifest.json", "evidence/infra", "files"),
    ):
        expected = json.loads((ROOT / file).read_text())[field]
        mismatches = [name for name, digest in expected.items()
                      if not (ROOT / base / name).exists() or
                      hashlib.sha256((ROOT / base / name).read_bytes()).hexdigest()
                      != digest]
        checks[file] = {"entries": len(expected), "mismatches": mismatches}
    return checks


record("historical_hash_integrity", integrity)
print("loading numeric dependencies", flush=True)
import numpy as np
from hamiltonianir.hir import PhysicalSystem, parse_doc
from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.passes.framework import OptimizationPass, system_fingerprint
from hamiltonianir.mir import build_mir, execute_mir
from hamiltonianir.validation import run_checks


def system(doc):
    return PhysicalSystem.from_doc(parse_doc(doc))


def coulomb_doc():
    return {
        "schema_version": "0.1", "name": "acceptance_coulomb",
        "particles": [
            {"id": "A", "species": "X", "mass": [1, "u"], "charge": [1, "e"]},
            {"id": "B", "species": "X", "mass": [1, "u"], "charge": [-1, "e"]},
        ],
        "boundary": {"type": "periodic", "box_lengths": [[2, "nm"]] * 3},
        "semantics": {"periodicity": "orthorhombic_min_image"},
        "energy_terms": [{"name": "coul", "operator": "coulomb_direct",
                          "selection": {"kind": "all_pairs"}, "parameter_refs": []}],
    }


def lambda_doc(same_r0=False):
    doc = coulomb_doc()
    doc["boundary"] = {"type": "vacuum"}
    doc["semantics"] = {"periodicity": "vacuum"}
    doc["parameters"] = [
        {"name": "ka", "value": [100, "kJ/mol/nm**2"]},
        {"name": "kb", "value": [400, "kJ/mol/nm**2"]},
        {"name": "ra", "value": [0.1, "nm"]},
        {"name": "rb", "value": [0.1 if same_r0 else 0.3, "nm"]},
    ]
    doc["lambda_parameters"] = [{"name": "q"}]
    doc["energy_terms"] = [{
        "name": "bond", "operator": "harmonic_bond",
        "selection": {"kind": "pair_list", "pairs": [["A", "B"]]},
        "lambda_scaling": {"lambda_name": "q", "endpoints_a": ["ka", "ra"],
                           "endpoints_b": ["kb", "rb"]},
    }]
    return doc


POS = np.array([[0., 0., 0.], [0.25, 0., 0.]])


def fingerprints():
    d0 = coulomb_doc()
    dcharge = copy.deepcopy(d0)
    dcharge["particles"][0]["charge"][0] = 2
    dbox = copy.deepcopy(d0)
    dbox["boundary"]["box_lengths"] = [[3, "nm"]] * 3
    ss = [system(d) for d in (d0, dcharge, dbox)]
    pos = np.array([[0., 0., 0.], [1.2, 0., 0.]])
    return {"fingerprints": [system_fingerprint(s) for s in ss],
            "reference_energies": [NumPyReferenceInterpreter(s).evaluate(pos).total_energy
                                   for s in ss],
            "all_fingerprints_equal": len({system_fingerprint(s) for s in ss}) == 1}


record("fingerprint_omits_charges_and_box", fingerprints)


def mir_name():
    d = coulomb_doc()
    d["energy_terms"][0]["name"] = "coul@custom"
    s = system(d)
    ref = NumPyReferenceInterpreter(s).evaluate(POS)
    try:
        out = execute_mir(build_mir(s), POS, np.array(s.boundary.box_nm),
                          np.array(s.particles.charges_e), {})
        return {"reference_energy": ref.total_energy, "mir_energy": out.total_energy}
    except Exception as exc:
        return {"accepted_by_schema": True, "reference_energy": ref.total_energy,
                "mir_exception": type(exc).__name__, "message": str(exc)}


record("mir_at_in_term_name", mir_name)


def nan_force_rule():
    s = system(coulomb_doc())
    ref = NumPyReferenceInterpreter(s)

    class NonfiniteForces:
        def evaluate(self, pos, lambdas):
            rep = ref.evaluate(pos, lambdas)
            terms = tuple(dataclasses.replace(t, forces=np.full_like(t.forces, np.nan))
                          for t in rep.terms)
            return dataclasses.replace(rep, terms=terms,
                                       forces=np.full_like(rep.forces, np.nan))

    checks = run_checks(s, POS, {}, rule_ids=["force_gradient_consistency"],
                        interpreter=NonfiniteForces())
    return {"status": checks[0].status,
            "nonfinite_residuals": {k: not np.isfinite(v)
                                    for k, v in checks[0].metrics["residuals"].items()}}


record("nan_forces_marked_pass", nan_force_rule)


def endpoint_rules():
    s = system(lambda_doc())
    return {str(lam): [o.to_json_dict() for o in run_checks(
        s, POS, {"q": lam}, rule_ids=["lambda_gradient_consistency"])]
        for lam in (0., 1.)}


record("lambda_endpoint_validation", endpoint_rules)


def pass_derivative():
    s = system(lambda_doc(same_r0=True))

    class SwapEndpoints(OptimizationPass):
        pass_id = "acceptance_swap_endpoints"

        def check_preconditions(self, _system):
            return None

        def apply(self, old):
            term = old.terms[0]
            ls = term.lambda_scaling
            new_ls = ls.model_copy(update={"endpoints_a": ls.endpoints_b,
                                          "endpoints_b": ls.endpoints_a})
            return dataclasses.replace(old, terms=(term.model_copy(
                update={"lambda_scaling": new_ls}),)), {}

    p = SwapEndpoints()
    new, _ = p.apply(s)
    old_rep = NumPyReferenceInterpreter(s).evaluate(POS, {"q": .5})
    new_rep = NumPyReferenceInterpreter(new).evaluate(POS, {"q": .5})
    result = p.run(s, POS, {"q": .5})
    return {"pass_accepted": result.applied, "equivalence": result.semantic_equivalence,
            "old_dudlambda": old_rep.terms[0].dudlambda,
            "new_dudlambda": new_rep.terms[0].dudlambda,
            "energy_equal": old_rep.total_energy == new_rep.total_energy,
            "force_equal": np.array_equal(old_rep.forces, new_rep.forces)}


record("pass_gate_ignores_lambda_derivative", pass_derivative)


def harmonic_overflow():
    d = lambda_doc()
    d["energy_terms"][0].pop("lambda_scaling")
    d["energy_terms"][0]["parameter_refs"] = ["ka", "ra"]
    d["parameters"][0]["value"][0] = 1e308
    s = system(d)
    pos = np.array([[0., 0., 0.], [2., 0., 0.]])
    rep = NumPyReferenceInterpreter(s).evaluate(pos)
    return {"energy_is_finite": bool(np.isfinite(rep.total_energy)),
            "forces_are_finite": bool(np.all(np.isfinite(rep.forces))),
            "raised": False}


record("harmonic_overflow_returns_nonfinite", harmonic_overflow)
print("loading JAX backend", flush=True)
from hamiltonianir.backends.jax import JAXBackend, JAXCompileCache
from hamiltonianir.backends.jax.cache import reset_process_cache
from hamiltonianir.runtime.autotuner import Autotuner, Candidate


def jit_lambda():
    reset_process_cache()
    s = system(lambda_doc())
    ref = NumPyReferenceInterpreter(s).evaluate(POS, {"q": .5})
    with tempfile.TemporaryDirectory(prefix="hamir-acceptance-jit-") as temp:
        out = JAXBackend(s).evaluate_jit(POS, {"q": .5},
                                        cache=JAXCompileCache(temp))
    return {"reference_energy": ref.total_energy, "jit_energy": out.total_energy,
            "reference_force_A_x": float(ref.forces[0, 0]),
            "jit_force_A_x": float(out.forces[0, 0]),
            "matches": bool(np.isclose(ref.total_energy, out.total_energy))}


record("jit_interpolates_parameters_instead_of_energies", jit_lambda)


def jit_cache_collision():
    reset_process_cache()
    d0 = coulomb_doc()
    d1 = copy.deepcopy(d0)
    d1["particles"][0]["charge"][0] = 2
    ss = [system(d) for d in (d0, d1)]
    with tempfile.TemporaryDirectory(prefix="hamir-acceptance-cache-") as temp:
        cache = JAXCompileCache(temp)
        e0 = JAXBackend(ss[0]).total_energy_jit(POS, {}, cache=cache)
        e1 = JAXBackend(ss[1]).total_energy_jit(POS, {}, cache=cache)
    ref1 = NumPyReferenceInterpreter(ss[1]).evaluate(POS).total_energy
    return {"first_jit_energy": e0, "changed_charge_jit_energy": e1,
            "changed_charge_reference_energy": ref1,
            "wrong_artifact_reused": bool(np.isclose(e0, e1) and not np.isclose(e1, ref1))}


record("jit_cache_reuses_wrong_charge_model", jit_cache_collision)


def autotune_gate_reuse():
    reset_process_cache()
    s = system(lambda_doc())
    with tempfile.TemporaryDirectory(prefix="hamir-acceptance-tuner-") as temp:
        root = Path(temp)
        cache = JAXCompileCache(root / "jit")

        def build(sys):
            backend = JAXBackend(sys)
            return lambda pos, lam: backend.evaluate_jit(pos, lam, cache=cache)

        candidates = [Candidate("jax/jit", build)]
        tuner = Autotuner(root / "decisions")
        d0 = tuner.tune(s, POS, {"q": 0.}, candidates, repeats=1, warmup=0)
        d1 = tuner.tune(s, POS, {"q": .5}, candidates, repeats=1, warmup=0)
        fresh = Autotuner(root / "fresh").tune(
            s, POS, {"q": .5}, candidates, repeats=1, warmup=0)
        return {"endpoint_choice": d0.chosen,
                "midpoint_cached_choice": d1.chosen, "midpoint_cache_hit": d1.cache_hit,
                "midpoint_cached_status": d1.results[0]["status"],
                "midpoint_fresh_status": fresh.results[0]["status"],
                "midpoint_fresh_fallback": fresh.fallback_used}


record("autotuner_cached_gate_bypasses_new_lambda", autotune_gate_reuse)
print("acceptance probes complete", flush=True)
