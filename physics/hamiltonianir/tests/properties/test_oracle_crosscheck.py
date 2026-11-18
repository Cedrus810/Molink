"""Independent-oracle cross-check of the shared test generator.

Closes the HANDOFF §2 gap: fuzzer / random parity / defect cases all draw
from tests/helpers.py; these tests anchor that generator's output to an
oracle (tests/oracle.py) with no imports from the package under test.
"""

from __future__ import annotations

import numpy as np
import pytest

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.hir import PhysicalSystem, parse_doc
from tests.helpers import build_case
from tests.oracle import oracle_energy, oracle_forces_fd

FD_POLICY_THRESHOLD = 1e-6  # force_fd_v1 threshold (same metric)


def _scaled(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b))) / \
        max(float(np.max(np.abs(b))), 1.0)


def _oracle_term(doc_dict, pos, lam, name):
    """Per-term oracle energy: terms are additive, so evaluating the full
    oracle with only that term enabled is exact."""
    filtered = {**doc_dict,
                "energy_terms": [t for t in doc_dict["energy_terms"]
                                 if t["name"] == name]}
    return oracle_energy(filtered, pos, lam)


@pytest.mark.parametrize("n,seed,periodic,with_lam", [
    (2, 0, True, False),
    (3, 11, True, True),
    (4, 42, False, False),
    (5, 33, True, True),
    (6, 99, True, False),
    (6, 7, False, True),
])
def test_generator_energy_matches_oracle(n, seed, periodic, with_lam):
    doc_dict, pos, lam = build_case(n, seed, periodic, with_lam)
    system = PhysicalSystem.from_doc(parse_doc(doc_dict))
    ref = NumPyReferenceInterpreter(system).evaluate(pos, lam)
    expected = oracle_energy(doc_dict, pos, lam)
    assert abs(ref.total_energy - expected) / max(abs(expected), 1.0) \
        < 1e-12, (seed, ref.total_energy, expected)
    # per-term anchoring: bonds / lj / coul individually
    for term in doc_dict["energy_terms"]:
        t_ref = ref.term(term["name"]).energy
        t_orc = _oracle_term(doc_dict, pos, lam, term["name"])
        assert abs(t_ref - t_orc) / max(abs(t_orc), 1.0) < 1e-12, \
            (seed, term["name"])


@pytest.mark.parametrize("n,seed,periodic,with_lam", [
    (4, 42, False, False),
    (5, 33, True, True),
    (6, 99, True, False),
])
def test_generator_forces_match_oracle_finite_difference(
        n, seed, periodic, with_lam):
    doc_dict, pos, lam = build_case(n, seed, periodic, with_lam)
    system = PhysicalSystem.from_doc(parse_doc(doc_dict))
    ref = NumPyReferenceInterpreter(system).evaluate(pos, lam)
    fd = oracle_forces_fd(doc_dict, pos, lam)
    assert _scaled(fd, ref.forces) < FD_POLICY_THRESHOLD


@pytest.mark.parametrize("seed", [3, 17, 91])
def test_fuzz_cases_match_oracle(seed):
    """The actual fuzzer output path (fuzz_case_doc incl. lambda attach)
    anchored to the oracle, energies and terms."""
    from hamiltonianir.validation.fuzzing.generator import fuzz_case_doc
    doc_dict, pos, lam = fuzz_case_doc(seed)
    system = PhysicalSystem.from_doc(parse_doc(doc_dict))
    ref = NumPyReferenceInterpreter(system).evaluate(pos, lam)
    expected = oracle_energy(doc_dict, pos, lam)
    assert abs(ref.total_energy - expected) / max(abs(expected), 1.0) \
        < 1e-12, seed
    for term in doc_dict["energy_terms"]:
        t_ref = ref.term(term["name"]).energy
        t_orc = _oracle_term(doc_dict, pos, lam, term["name"])
        assert abs(t_ref - t_orc) / max(abs(t_orc), 1.0) < 1e-12, \
            (seed, term["name"])
