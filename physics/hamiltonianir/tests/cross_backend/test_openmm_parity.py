"""M1: NumPy reference vs OpenMM cross-backend parity.

Only same-semantics configurations are compared (construction plan §6.3):
identical IR, identical exclusions, identical constants. Thresholds come
from tolerance_policies/m1_parity_v1.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

openmm = pytest.importorskip("openmm")

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter  # noqa: E402
from hamiltonianir.backends.openmm import OpenMMBackend, check_capability  # noqa: E402
from hamiltonianir.errors import UnsupportedFeatureError  # noqa: E402
from hamiltonianir.hir import PhysicalSystem, doc_from_yaml, parse_doc  # noqa: E402
from tests.helpers import build_case  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
POLICY = json.loads((ROOT / "tolerance_policies" / "m1_parity_v1.json")
                    .read_text())
THRESHOLD = POLICY["threshold"]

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
    cases.append(("m0_demo_pbc", doc, pos, {"q": 0.5}))
    cases.append(("m0_demo_lam0", doc, pos, {"q": 0.0}))
    cases.append(("m0_demo_lam1", doc, pos, {"q": 1.0}))

    for name, pos, lam in (
        ("harmonic_diatomic",
         np.array([[0.0, 0, 0], [0.18, 0, 0]]), {}),
        ("lj_dimer",
         np.array([[0.0, 0, 0], [0.4, 0, 0]]), {}),
        ("lj_cluster_lambda", CLUSTER_POS, {"q": 0.5}),
        ("lj_cluster_lambda_l0", CLUSTER_POS, {"q": 0.0}),
        ("lj_cluster_lambda_l1", CLUSTER_POS, {"q": 1.0}),
    ):
        base = name.removesuffix("_l0").removesuffix("_l1")
        d = doc_from_yaml((ROOT / "tests" / "corpus" / f"{base}.yaml")
                          .read_text())
        cases.append((name, d, pos, lam))

    for n, seed, periodic, with_lam in ((3, 11, True, True), (5, 5, False, False),
                                        (6, 99, True, False)):
        doc_dict, pos, lam = build_case(n, seed, periodic, with_lam)
        cases.append((f"random_{n}_{seed}_{periodic}_{with_lam}",
                      parse_doc(doc_dict), pos, lam))
    return cases


@pytest.mark.parametrize("name,doc,pos,lam", parity_cases(),
                         ids=[c[0] for c in parity_cases()])
def test_openmm_parity(name, doc, pos, lam):
    system = PhysicalSystem.from_doc(doc)
    ref = NumPyReferenceInterpreter(system).evaluate(pos, lam)
    omm = OpenMMBackend(system).evaluate(pos, lam)

    assert len(omm.terms) == len(ref.terms)
    worst_e = worst_f = 0.0
    for r, o in zip(ref.terms, omm.terms):
        assert r.name == o.name
        e = abs(r.energy - o.energy) / max(abs(r.energy), 1.0)
        f = float(np.max(np.abs(r.forces - o.forces))) / \
            max(float(np.max(np.abs(r.forces))), 1.0)
        if r.dudlambda is not None:
            e = max(e, abs(r.dudlambda - o.dudlambda) /
                    max(abs(r.dudlambda), 1.0))
        worst_e = max(worst_e, e)
        worst_f = max(worst_f, f)
    assert worst_e < THRESHOLD, (name, worst_e)
    assert worst_f < THRESHOLD, (name, worst_f)


def test_capability_rejection_on_unknown_operator():
    import dataclasses

    doc_dict, _, _ = build_case(3, 1)
    system = PhysicalSystem.from_doc(parse_doc(doc_dict))
    # simulate a future/unknown operator bypassing doc validation
    terms = list(system.terms)
    terms[0] = terms[0].model_copy(update={"operator": "morse"})
    broken = dataclasses.replace(system, terms=tuple(terms))
    with pytest.raises(UnsupportedFeatureError) as ei:
        check_capability(broken)
    assert ei.value.code == "HI-CAP-003"
