"""M4: NumPy reference vs JAX parity + autograd force consistency.

JAX import failure skips the module (env-dependent), matching the M1
pattern. Thresholds from tolerance_policies/m4_parity_v1.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter  # noqa: E402
from hamiltonianir.backends.jax import JAXBackend  # noqa: E402
from hamiltonianir.errors import UnsupportedFeatureError  # noqa: E402
from hamiltonianir.hir import PhysicalSystem, doc_from_yaml, parse_doc  # noqa: E402
from tests.helpers import build_case  # noqa: E402

import jax  # noqa: E402
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
POLICY = json.loads((ROOT / "tolerance_policies" / "m4_parity_v1.json")
                    .read_text())
THRESHOLD = POLICY["threshold"]
AUTOGRAD_THRESHOLD = POLICY["autograd_threshold"]

CLUSTER_POS = np.array([
    [0.31, 0.42, 0.35], [0.68, 0.30, 0.28], [0.41, 0.71, 0.61],
    [0.83, 0.68, 0.91], [0.17, 0.83, 0.87], [0.90, 0.25, 0.60],
    [0.55, 0.50, 0.95], [0.23, 0.15, 0.72],
])


def parity_cases():
    cases = []
    doc = parse_doc(json.loads(
        (ROOT / "examples" / "m0_demo.json").read_text()))
    pos = np.asarray(json.loads(
        (ROOT / "examples" / "m0_demo_positions.json").read_text()))
    for tag, lam in (("pbc", {"q": 0.5}), ("lam0", {"q": 0.0}),
                     ("lam1", {"q": 1.0})):
        cases.append((f"m0_demo_{tag}", doc, pos, lam))
    for name, pos, lam in (
        ("harmonic_diatomic",
         np.array([[0.0, 0, 0], [0.18, 0, 0]]), {}),
        ("lj_dimer", np.array([[0.0, 0, 0], [0.4, 0, 0]]), {}),
        ("lj_cluster_lambda", CLUSTER_POS, {"q": 0.5}),
    ):
        d = doc_from_yaml((ROOT / "tests" / "corpus" / f"{name}.yaml")
                          .read_text())
        cases.append((name, d, pos, lam))
    for n, seed, periodic, with_lam in ((3, 11, True, True),
                                        (5, 5, False, False),
                                        (6, 99, True, False)):
        doc_dict, pos, lam = build_case(n, seed, periodic, with_lam)
        cases.append((f"random_{n}_{seed}_{periodic}_{with_lam}",
                      parse_doc(doc_dict), pos, lam))
    return cases


@pytest.mark.parametrize("name,doc,pos,lam", parity_cases(),
                         ids=[c[0] for c in parity_cases()])
def test_jax_parity(name, doc, pos, lam):
    system = PhysicalSystem.from_doc(doc)
    ref = NumPyReferenceInterpreter(system).evaluate(pos, lam)
    out = JAXBackend(system).evaluate(pos, lam)
    worst_e = worst_f = 0.0
    for r, o in zip(ref.terms, out.terms):
        assert r.name == o.name
        worst_e = max(worst_e, abs(r.energy - o.energy) /
                      max(abs(r.energy), 1.0))
        worst_f = max(worst_f, float(np.max(np.abs(r.forces - o.forces))) /
                      max(float(np.max(np.abs(r.forces))), 1.0))
        if r.dudlambda is not None:
            worst_e = max(worst_e, abs(r.dudlambda - o.dudlambda) /
                          max(abs(r.dudlambda), 1.0))
    assert worst_e < THRESHOLD, (name, worst_e)
    assert worst_f < THRESHOLD, (name, worst_f)


def test_jax_autograd_matches_explicit_forces():
    """dU/dq from jax.grad must equal -F from the explicit scatter."""
    for n, seed, periodic, with_lam in ((4, 42, False, False),
                                        (5, 33, True, True)):
        doc_dict, pos, lambdas = build_case(n, seed, periodic, with_lam)
        system = PhysicalSystem.from_doc(parse_doc(doc_dict))
        backend = JAXBackend(system)
        rep = backend.evaluate(pos, lambdas)

        def total_energy(q):
            e, _ = backend._energy_forces_pairsum(q)
            return e

        # energy of the whole system via the same kernels
        def energy_of(q):
            total = 0.0
            for entry in backend._static:
                bound = entry["bound"]
                if bound.lambda_name is None:
                    params = entry["variants"][0][1]
                    qq = params.get("qq") if \
                        bound.operator == "coulomb_direct" else None
                    e, _ = backend._term_energies_forces(
                        q, entry, params, qq=qq)
                else:
                    t = float(lambdas[bound.lambda_name])
                    pa = entry["variants"][0][1]
                    pb = entry["variants"][1][1]
                    is_coul = bound.operator == "coulomb_direct"
                    ua, _ = backend._term_energies_forces(
                        q, entry, pa, qq=pa.get("qq") if is_coul else None)
                    ub, _ = backend._term_energies_forces(
                        q, entry, pb, qq=pb.get("qq") if is_coul else None)
                    e = (1 - t) * ua + t * ub
                total = total + e
            return total

        q = jnp.asarray(pos)
        grad = jax.grad(energy_of)(q)
        residual = float(np.max(np.abs(rep.forces + np.asarray(grad)))) / \
            max(float(np.max(np.abs(rep.forces))), 1.0)
        assert residual < AUTOGRAD_THRESHOLD, (seed, residual)


def test_jax_jit_matches_non_jit():
    doc_dict, pos, lambdas = build_case(5, 21, periodic=True,
                                        with_lambda=True)
    system = PhysicalSystem.from_doc(parse_doc(doc_dict))
    backend = JAXBackend(system)
    rep = backend.evaluate(pos, lambdas)
    jit_energy = backend.total_energy_jit(pos, lambdas)
    assert jit_energy == pytest.approx(rep.total_energy, rel=1e-14)


def test_jax_capability_rejection():
    import dataclasses
    doc_dict, _, _ = build_case(3, 3)
    system = PhysicalSystem.from_doc(parse_doc(doc_dict))
    terms = list(system.terms)
    terms[0] = terms[0].model_copy(update={"operator": "morse"})
    broken = dataclasses.replace(system, terms=tuple(terms))
    with pytest.raises(UnsupportedFeatureError) as ei:
        JAXBackend(broken)
    assert ei.value.code == "HI-CAP-004"
