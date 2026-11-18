"""Regression tests for the 2026-10-26 acceptance blockers A1-A5
(docs/ACCEPTANCE_REVIEW_2026-10-26.md). Each test reproduces the probe
that failed in evidence/acceptance-2026-10-26/ and asserts the fixed
behaviour."""

from __future__ import annotations

import copy
import dataclasses
import json

import numpy as np
import pytest

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.hir import PhysicalSystem, parse_doc
from hamiltonianir.passes.framework import OptimizationPass, system_fingerprint
from hamiltonianir.validation import run_checks

POS = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]])


def _system(doc):
    return PhysicalSystem.from_doc(parse_doc(doc))


def _coulomb_doc():
    return {
        "schema_version": "0.1", "name": "acceptance_coulomb",
        "particles": [
            {"id": "A", "species": "X", "mass": [1, "u"], "charge": [1, "e"]},
            {"id": "B", "species": "X", "mass": [1, "u"], "charge": [-1, "e"]},
        ],
        "boundary": {"type": "periodic", "box_lengths": [[2, "nm"]] * 3},
        "semantics": {"periodicity": "orthorhombic_min_image"},
        "energy_terms": [{"name": "coul", "operator": "coulomb_direct",
                          "selection": {"kind": "all_pairs"},
                          "parameter_refs": []}],
    }


def _bond_lambda_doc(rb=0.3):
    """Harmonic bond whose k AND r0 change between endpoints: U is not
    linear in r0, so parameter mixing != energy mixing."""
    doc = _coulomb_doc()
    doc["boundary"] = {"type": "vacuum"}
    doc["semantics"] = {"periodicity": "vacuum"}
    doc["parameters"] = [
        {"name": "ka", "value": [100, "kJ/mol/nm**2"]},
        {"name": "kb", "value": [400, "kJ/mol/nm**2"]},
        {"name": "ra", "value": [0.1, "nm"]},
        {"name": "rb", "value": [rb, "nm"]},
    ]
    doc["lambda_parameters"] = [{"name": "q"}]
    doc["energy_terms"] = [{
        "name": "bond", "operator": "harmonic_bond",
        "selection": {"kind": "pair_list", "pairs": [["A", "B"]]},
        "lambda_scaling": {"lambda_name": "q", "endpoints_a": ["ka", "ra"],
                           "endpoints_b": ["kb", "rb"]},
    }]
    return doc


def _lj_sigma_lambda_doc():
    """LJ with sigma AND epsilon changing (U non-linear in sigma)."""
    doc = _bond_lambda_doc()
    doc["parameters"] = [
        {"name": "sa", "value": [0.20, "nm"]},
        {"name": "sb", "value": [0.30, "nm"]},
        {"name": "ea", "value": [0.5, "kJ/mol"]},
        {"name": "eb", "value": [1.5, "kJ/mol"]},
    ]
    doc["energy_terms"] = [{
        "name": "lj", "operator": "lennard_jones",
        "selection": {"kind": "all_pairs"},
        "lambda_scaling": {"lambda_name": "q", "endpoints_a": ["sa", "ea"],
                           "endpoints_b": ["sb", "eb"]},
    }]
    return doc


# --- A1: JIT mixes endpoint energies, not parameters ---------------------

@pytest.mark.parametrize("make_doc", [_bond_lambda_doc, _lj_sigma_lambda_doc])
@pytest.mark.parametrize("lam", [0.0, 0.3, 0.5, 1.0])
def test_a1_jit_matches_reference_for_nonlinear_parameters(tmp_path,
                                                           make_doc, lam):
    pytest.importorskip("jax")
    from hamiltonianir.backends.jax import JAXBackend, JAXCompileCache
    from hamiltonianir.backends.jax.cache import reset_process_cache

    reset_process_cache()
    system = _system(make_doc())
    ref = NumPyReferenceInterpreter(system).evaluate(POS, {"q": lam})
    out = JAXBackend(system).evaluate_jit(POS, {"q": lam},
                                          cache=JAXCompileCache(tmp_path))
    assert out.total_energy == pytest.approx(ref.total_energy, rel=1e-12,
                                             abs=1e-12)
    np.testing.assert_allclose(out.forces, ref.forces, rtol=1e-10,
                               atol=1e-10)


def test_a1_probe_values():
    """The exact acceptance probe: NumPy 1.625, JIT used to give 0.625."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    from hamiltonianir.backends.jax import JAXBackend

    system = _system(_bond_lambda_doc())
    backend = JAXBackend(system)
    fn = backend._build_compiled_energy_fn(1)
    pos = jnp.asarray(POS)
    t = jnp.asarray([0.5])
    assert float(fn(pos, t)) == pytest.approx(1.625, rel=1e-12)
    # dU/dlambda through the compiled graph = U_B - U_A
    ref = NumPyReferenceInterpreter(system).evaluate(POS, {"q": 0.5})
    dudl = float(jax.grad(fn, argnums=1)(pos, t)[0])
    assert dudl == pytest.approx(ref.terms[0].dudlambda, rel=1e-12)


# --- A2: fingerprint covers charges / box / boundary / pair map ----------

def test_a2_fingerprint_sensitive_to_captured_constants():
    base = _coulomb_doc()
    charge = copy.deepcopy(base)
    charge["particles"][0]["charge"][0] = 2
    box = copy.deepcopy(base)
    box["boundary"]["box_lengths"] = [[3, "nm"]] * 3
    vacuum = copy.deepcopy(base)
    vacuum["boundary"] = {"type": "vacuum"}
    vacuum["semantics"] = {"periodicity": "vacuum"}
    three = copy.deepcopy(base)
    three["particles"].append({"id": "C", "species": "X",
                               "mass": [1, "u"], "charge": [0, "e"]})
    pairs_a = copy.deepcopy(three)
    pairs_a["energy_terms"][0]["selection"] = {
        "kind": "pair_list", "pairs": [["A", "B"]]}
    pairs_b = copy.deepcopy(three)
    pairs_b["energy_terms"][0]["selection"] = {
        "kind": "pair_list", "pairs": [["A", "C"]]}
    fps = [system_fingerprint(_system(d))
           for d in (base, charge, box, vacuum, pairs_a, pairs_b)]
    assert len(set(fps)) == len(fps)


def test_a2_sequential_jit_does_not_reuse_other_charge_model(tmp_path):
    pytest.importorskip("jax")
    from hamiltonianir.backends.jax import JAXBackend, JAXCompileCache
    from hamiltonianir.backends.jax.cache import reset_process_cache

    reset_process_cache()
    d0 = _coulomb_doc()
    d1 = copy.deepcopy(d0)
    d1["particles"][0]["charge"][0] = 2
    cache = JAXCompileCache(tmp_path)
    for doc in (d0, d1):
        system = _system(doc)
        e = JAXBackend(system).total_energy_jit(POS, {}, cache=cache)
        ref = NumPyReferenceInterpreter(system).evaluate(POS).total_energy
        assert e == pytest.approx(ref, rel=1e-12)


# --- A3: non-finite observables never pass -------------------------------

@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a3_nonfinite_forces_fail_gradient_rule(bad):
    system = _system(_coulomb_doc())
    ref = NumPyReferenceInterpreter(system)

    class Broken:
        def evaluate(self, pos, lambdas):
            rep = ref.evaluate(pos, lambdas)
            terms = tuple(dataclasses.replace(
                t, forces=np.full_like(t.forces, bad)) for t in rep.terms)
            return dataclasses.replace(rep, terms=terms,
                                       forces=np.full_like(rep.forces, bad))

    out = run_checks(system, POS, {}, rule_ids=["force_gradient_consistency"],
                     interpreter=Broken())[0]
    assert out.status == "fail"
    assert "forces" in out.metrics["nonfinite_observables"]
    # strict JSON export keeps the non-finite residual visible
    json.dumps(out.to_json_dict(), allow_nan=False)


def test_a3_nonfinite_dudlambda_fails_lambda_rule():
    system = _system(_bond_lambda_doc())
    ref = NumPyReferenceInterpreter(system)

    class Broken:
        def evaluate(self, pos, lambdas):
            rep = ref.evaluate(pos, lambdas)
            terms = tuple(dataclasses.replace(t, dudlambda=np.nan)
                          for t in rep.terms)
            return dataclasses.replace(rep, terms=terms)

    out = run_checks(system, POS, {"q": 0.5},
                     rule_ids=["lambda_gradient_consistency"],
                     interpreter=Broken())[0]
    assert out.status == "fail"
    json.dumps(out.to_json_dict(), allow_nan=False)


# --- A4: pass gate covers dU/dlambda and lambda endpoints ----------------

class _SwapEndpoints(OptimizationPass):
    pass_id = "test_swap_endpoints"

    def check_preconditions(self, _system):
        return None

    def apply(self, old):
        term = old.terms[0]
        ls = term.lambda_scaling
        new_ls = ls.model_copy(update={"endpoints_a": ls.endpoints_b,
                                       "endpoints_b": ls.endpoints_a})
        return dataclasses.replace(old, terms=(term.model_copy(
            update={"lambda_scaling": new_ls}),)), {}


def test_a4_endpoint_swap_refused_even_when_energy_and_forces_match():
    # same r0 at both ends: at lambda=0.5 energy and forces are bitwise
    # equal, only dU/dlambda flips sign (+6.75 -> -6.75)
    system = _system(_bond_lambda_doc(rb=0.1))
    result = _SwapEndpoints().run(system, POS, {"q": 0.5})
    assert not result.applied
    assert result.refused_reason.startswith("MISMATCH")
    assert "dU/dq" in result.refused_reason


def test_a4_provenance_marks_numeric_witness_not_proof():
    from hamiltonianir.passes.safe import PairOrderCanonicalizationPass

    system = _system(_bond_lambda_doc())
    structural = PairOrderCanonicalizationPass().run(system)
    witnessed = PairOrderCanonicalizationPass().run(system, POS, {"q": 0.5})
    assert structural.details["equivalence_evidence"]["kind"] == \
        "structural_argument_only"
    ev = witnessed.details["equivalence_evidence"]
    assert ev["kind"] == "structural_argument_plus_numeric_witness"
    assert {"q": 0.0} in ev["lambda_points"]
    assert {"q": 1.0} in ev["lambda_points"]


# --- A5: autotuner cache hit re-gates at the current state ---------------

def test_a5_cached_choice_regated_when_lambda_changes(tmp_path):
    from hamiltonianir.runtime.autotuner import Autotuner, Candidate

    system = _system(_bond_lambda_doc())

    def endpoints_only(sys_):
        """Correct at lambda in {0, 1}; wrong (parameter-mixed) inside."""
        ref = NumPyReferenceInterpreter(sys_)

        def evaluate(pos, lambdas):
            t = lambdas["q"]
            if t in (0.0, 1.0):
                return ref.evaluate(pos, lambdas)
            rep = ref.evaluate(pos, lambdas)
            return dataclasses.replace(rep,
                                       total_energy=rep.total_energy - 1.0)
        return evaluate

    cands = [Candidate("endpoints_only", endpoints_only)]
    tuner = Autotuner(tmp_path)
    d0 = tuner.tune(system, POS, {"q": 0.0}, cands, repeats=1, warmup=0)
    assert d0.chosen == "endpoints_only" and not d0.fallback_used

    d1 = tuner.tune(system, POS, {"q": 0.5}, cands, repeats=1, warmup=0)
    assert not d1.cache_hit
    assert d1.fallback_used and d1.chosen == "numpy_ref"

    # a hit at a state where the choice still passes is re-gated and kept
    d2 = Autotuner(tmp_path / "again").tune(system, POS, {"q": 1.0}, cands,
                                            repeats=1, warmup=0)
    d3 = Autotuner(tmp_path / "again").tune(system, POS, {"q": 0.0}, cands,
                                            repeats=1, warmup=0)
    assert d2.chosen == d3.chosen == "endpoints_only"
    assert d3.cache_hit
    assert d3.results[-1]["status"] == "cache_hit_regated"


# --- A6: lambda-gradient rule completes at both endpoints ----------------

@pytest.mark.parametrize("lam", [0.0, 1.0])
def test_a6_lambda_rule_at_endpoints(lam):
    system = _system(_bond_lambda_doc())
    out = run_checks(system, POS, {"q": lam},
                     rule_ids=["lambda_gradient_consistency"])[0]
    assert out.status == "pass", out.to_json_dict()


def test_a6_bounded_fd_never_samples_outside_domain():
    from hamiltonianir.derivatives.finitediff import fd_scalar

    seen = []

    def f(x):
        seen.append(x)
        return 3.0 * x * x

    for x in (0.0, 1.0, 0.5):
        seen.clear()
        d = fd_scalar(x, f, lower=0.0, upper=1.0)
        assert all(0.0 <= s <= 1.0 for s in seen)
        assert d == pytest.approx(6.0 * x, abs=1e-8)


# --- A7: '@' in a user term name is just a name --------------------------

def test_a7_mir_executes_term_name_with_at():
    from hamiltonianir.mir import build_mir, execute_mir

    doc = _coulomb_doc()
    doc["energy_terms"][0]["name"] = "coul@custom"
    system = _system(doc)
    ref = NumPyReferenceInterpreter(system).evaluate(POS)
    out = execute_mir(build_mir(system), POS,
                      np.asarray(system.boundary.box_nm),
                      np.asarray(system.particles.charges_e), {})
    assert out.total_energy == ref.total_energy
    assert np.array_equal(out.forces, ref.forces)


# --- A8: overflow raises HI-EVL-002 instead of returning inf/nan ---------

def test_a8_harmonic_overflow_raises():
    from hamiltonianir.errors import EvaluationError

    doc = _bond_lambda_doc()
    doc["energy_terms"][0].pop("lambda_scaling")
    doc["energy_terms"][0]["parameter_refs"] = ["ka", "ra"]
    doc["parameters"][0]["value"][0] = 1e308
    system = _system(doc)
    pos = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    with pytest.raises(EvaluationError) as info:
        NumPyReferenceInterpreter(system).evaluate(pos)
    assert info.value.code == "HI-EVL-002"
