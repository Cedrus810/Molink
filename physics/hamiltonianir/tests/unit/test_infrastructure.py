"""Infrastructure batch tests: MIR execution engine, JAX compile cache,
autotuner, device placement interface."""

from __future__ import annotations

import json

import numpy as np
import pytest

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.hir import PhysicalSystem, parse_doc
from tests.helpers import build_case


@pytest.fixture(scope="module")
def case():
    doc, pos, lam = build_case(5, 33, periodic=True, with_lambda=True)
    system = PhysicalSystem.from_doc(parse_doc(doc))
    return system, pos, lam


# --- MIR execution engine ------------------------------------------------

def test_mir_graph_is_complete_and_executable(case):
    """build_mir -> throw the system away -> execute the graph -> the
    same numbers. This is the graph-completeness property."""
    from hamiltonianir.mir import build_mir, execute_mir

    system, pos, lam = case
    graph = build_mir(system)
    box = np.asarray(system.boundary.box_nm) \
        if system.boundary.mode == "periodic" else None
    charges = np.asarray(system.particles.charges_e)

    ref = NumPyReferenceInterpreter(system).evaluate(pos, lam)
    out = execute_mir(graph, pos, box, charges, lam)

    assert out.total_energy == ref.total_energy  # bitwise
    assert np.array_equal(out.forces, ref.forces)
    assert [t.name for t in out.terms] == [t.name for t in ref.terms]
    for a, b in zip(out.terms, ref.terms):
        assert a.dudlambda == b.dudlambda


def test_mir_execution_requires_lambda_value(case):
    from hamiltonianir.errors import SemanticsError
    from hamiltonianir.mir import build_mir, execute_mir

    system, pos, _ = case
    graph = build_mir(system)
    box = np.asarray(system.boundary.box_nm)
    charges = np.asarray(system.particles.charges_e)
    with pytest.raises(SemanticsError) as ei:
        execute_mir(graph, pos, box, charges, {})
    assert ei.value.code == "HI-SEM-003"


def test_mir_execution_on_vacuum_system_without_lambda():
    doc, pos, _ = build_case(4, 7, periodic=False, with_lambda=False)
    system = PhysicalSystem.from_doc(parse_doc(doc))
    from hamiltonianir.mir import build_mir, execute_mir
    ref = NumPyReferenceInterpreter(system).evaluate(pos)
    out = execute_mir(build_mir(system), pos, None,
                      np.asarray(system.particles.charges_e), {})
    assert out.total_energy == ref.total_energy
    assert np.array_equal(out.forces, ref.forces)


# --- JAX compile cache ----------------------------------------------------

jax = pytest.importorskip("jax")


@pytest.fixture(autouse=True)
def _clean_process_cache():
    """Cache decisions must be tested from a clean in-memory state; disk
    entries stay in tmp_path anyway."""
    from hamiltonianir.backends.jax import cache as jax_cache
    jax_cache.reset_process_cache()
    yield
    jax_cache.reset_process_cache()


@pytest.fixture()
def jax_env():
    jax.config.update("jax_enable_x64", True)
    from hamiltonianir.backends.jax import JAXBackend
    return JAXBackend


def test_cache_key_stable_under_construction_order(tmp_path, jax_env):
    from hamiltonianir.backends.jax import JAXCompileCache
    doc1, pos, lam = build_case(5, 33, periodic=True, with_lambda=True)
    sys1 = PhysicalSystem.from_doc(parse_doc(doc1))
    doc2 = parse_doc(doc1).model_dump(mode="json")
    doc2["particles"] = list(reversed(doc2["particles"]))
    sys2 = PhysicalSystem.from_doc(parse_doc(doc2))

    cache = JAXCompileCache(cache_dir=tmp_path)
    k1 = cache.get_or_compile(sys1, jax_env(sys1))[1]["cache_key"]
    k2 = cache.get_or_compile(sys2, jax_env(sys2))[1]["cache_key"]
    assert k1 == k2


def test_cache_hit_and_persistence(tmp_path, jax_env):
    from hamiltonianir.backends.jax import JAXCompileCache
    doc, pos, lam = build_case(5, 33, periodic=True, with_lambda=True)
    system = PhysicalSystem.from_doc(parse_doc(doc))

    cache = JAXCompileCache(cache_dir=tmp_path)
    b1 = jax_env(system)
    meta1 = b1.total_energy_jit(pos, lam, cache=cache)  # compile
    entry = json.loads(next(
        (tmp_path / f).read_text() for f in
        __import__("os").listdir(tmp_path) if f.endswith(".json")))
    assert entry["compilations"] == 1
    assert entry["ir_fingerprint"] and entry["environment_id"]
    assert entry["precision"] == "float64"
    assert entry["pass_config"] == {}
    assert entry["backend"]["name"] == "jax"

    # fresh backend + same cache dir: key hit (cross-process semantics)
    b2 = jax_env(system)
    b2.total_energy_jit(pos, lam, cache=cache)
    entry = json.loads(next(
        (tmp_path / f).read_text() for f in
        __import__("os").listdir(tmp_path) if f.endswith(".json")))
    assert entry["compilations"] == 1  # no second compile recorded
    assert entry["process_hits"] + entry.get("cross_process_hits", 0) >= 1

    # same lambda machinery, different lambda value: traced, no recompile
    e03 = b2.total_energy_jit(pos, {"q": 0.3}, cache=cache)
    e07 = b2.total_energy_jit(pos, {"q": 0.7}, cache=cache)
    ref03 = NumPyReferenceInterpreter(system).evaluate(pos, {"q": 0.3})
    ref07 = NumPyReferenceInterpreter(system).evaluate(pos, {"q": 0.7})
    assert e03 == pytest.approx(ref03.total_energy, rel=1e-12)
    assert e07 == pytest.approx(ref07.total_energy, rel=1e-12)
    _ = meta1


def test_evaluate_jit_forces_match_reference(tmp_path, jax_env):
    from hamiltonianir.backends.jax import JAXCompileCache
    doc, pos, lam = build_case(5, 33, periodic=True, with_lambda=True)
    system = PhysicalSystem.from_doc(parse_doc(doc))
    ref = NumPyReferenceInterpreter(system).evaluate(pos, lam)
    out = jax_env(system).evaluate_jit(
        pos, lam, cache=JAXCompileCache(cache_dir=tmp_path))
    assert out.total_energy == pytest.approx(ref.total_energy, rel=1e-12)
    scale = max(float(np.max(np.abs(ref.forces))), 1.0)
    assert float(np.max(np.abs(out.forces - ref.forces))) / scale < 1e-9
    assert out.terms == ()  # aggregate-only path, documented


# --- Autotuner ------------------------------------------------------------

def test_autotuner_picks_correct_and_rejects_broken(tmp_path, case):
    from hamiltonianir.runtime.autotuner import Autotuner, Candidate

    system, pos, lam = case

    def broken_build(system):  # wrong physics, instant
        def fn(positions, lambdas):
            rep = NumPyReferenceInterpreter(system).evaluate(positions,
                                                             lambdas)
            from hamiltonianir.backends.numpy_ref.report import EnergyReport
            return EnergyReport(terms=rep.terms,
                                total_energy=rep.total_energy * 2.0,
                                forces=-rep.forces, lambdas=lambdas)
        return fn

    candidates = [
        Candidate("broken_fast", broken_build, staticmethod(lambda: True)),
    ] + [c for c in __import__(
        "hamiltonianir.runtime.autotuner",
        fromlist=["default_candidates"]).default_candidates()]

    decision = Autotuner(cache_dir=tmp_path).tune(system, pos, lam,
                                                  candidates=candidates,
                                                  repeats=5, warmup=1)
    assert decision.chosen != "broken_fast"
    broken_row = next(r for r in decision.results
                      if r["name"] == "broken_fast")
    assert broken_row["status"] == "rejected_by_gate"
    assert not decision.fallback_used
    assert decision.chosen in {r["name"] for r in decision.results
                               if r.get("status") == "ok"}


def test_autotuner_decision_cached_and_reproducible(tmp_path, case):
    from hamiltonianir.runtime.autotuner import Autotuner

    system, pos, lam = case
    tuner = Autotuner(cache_dir=tmp_path)
    d1 = tuner.tune(system, pos, lam, repeats=5, warmup=1)
    d2 = tuner.tune(system, pos, lam, repeats=5, warmup=1)
    assert not d1.cache_hit and d2.cache_hit
    assert d1.chosen == d2.chosen
    assert d1.cache_key == d2.cache_key


def test_autotuner_fallback_when_all_rejected(tmp_path, case):
    from hamiltonianir.runtime.autotuner import Autotuner, Candidate

    system, pos, lam = case

    def broken(system):
        def fn(positions, lambdas):
            raise RuntimeError("boom")
        return fn

    decision = Autotuner(cache_dir=tmp_path).tune(
        system, pos, lam,
        candidates=[Candidate("broken", broken,
                              staticmethod(lambda: True))],
        repeats=3, warmup=1)
    assert decision.fallback_used
    assert decision.chosen == "numpy_ref"


# --- Device placement interface -------------------------------------------

def test_device_enumeration_and_single_placement(case):
    from hamiltonianir.backends.devices import (
        SingleDevicePlacement,
        available_devices,
    )
    from hamiltonianir.mir import build_mir

    system, _, _ = case
    devices = available_devices()
    assert any(d.device_id == "host" for d in devices)
    plan = SingleDevicePlacement().plan(build_mir(system), devices)
    terminals = {k.term_name for k in build_mir(system).pair_kernels}
    assert set(plan.assignments) == terminals
    assert len(set(plan.assignments.values())) == 1


def test_validate_plan_rejects_unknown_device_and_incomplete(case):
    from hamiltonianir.backends.devices import (
        Device,
        DevicePlan,
        SingleDevicePlacement,
        validate_plan,
    )
    from hamiltonianir.errors import UnsupportedFeatureError
    from hamiltonianir.mir import build_mir

    system, _, _ = case
    graph = build_mir(system)
    devices = [Device("host", "cpu", "host")]
    good = SingleDevicePlacement().plan(graph, devices)
    validate_plan(good, devices, graph)  # no raise

    bad = DevicePlan({**good.assignments, "bonds": "cuda:9"})
    with pytest.raises(UnsupportedFeatureError) as ei:
        validate_plan(bad, devices, graph)
    assert ei.value.code == "HI-CAP-005"

    incomplete = DevicePlan({k: "host" for k in list(good.assignments)[:-1]})
    with pytest.raises(UnsupportedFeatureError) as ei:
        validate_plan(incomplete, devices, graph)
    assert ei.value.code == "HI-CAP-005"


def test_multi_device_placement_refuses_with_hi_cap_005(case):
    from hamiltonianir.backends.devices import (
        MultiDevicePlacement,
        available_devices,
    )
    from hamiltonianir.errors import UnsupportedFeatureError
    from hamiltonianir.mir import build_mir

    system, _, _ = case
    with pytest.raises(UnsupportedFeatureError) as ei:
        MultiDevicePlacement().plan(build_mir(system), available_devices())
    assert ei.value.code == "HI-CAP-005"
    assert "M5" in str(ei.value)


def test_jax_backend_device_validation(jax_env):
    from hamiltonianir.errors import UnsupportedFeatureError
    doc, _, _ = build_case(3, 5)
    system = PhysicalSystem.from_doc(parse_doc(doc))
    backend = jax_env(system, device="cpu:0")  # exists even without GPU
    assert backend.device is not None
    with pytest.raises(UnsupportedFeatureError) as ei:
        jax_env(system, device="cuda:42")
    assert ei.value.code == "HI-CAP-005"
