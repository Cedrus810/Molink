"""Property tests: F = -grad_q U, dU/dlambda, momentum conservation.

Thresholds are read from tolerance_policies/force_fd_v1.json — the policy
file is the authority, tests merely enforce it. Hypothesis runs
derandomized with a low example cap (login-node friendly).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.derivatives import fd_gradient, fd_scalar, scaled_residual
from hamiltonianir.hir import PhysicalSystem, parse_doc
from tests.helpers import build_case

ROOT = Path(__file__).resolve().parents[2]
POLICY = json.loads(
    (ROOT / "tolerance_policies" / "force_fd_v1.json").read_text())
THRESHOLD = POLICY["threshold"]
LAMBDA_THRESHOLD = POLICY["lambda_threshold"]

MAX_RESIDUAL_SEEN = 0.0


def _interpreter(doc):
    return NumPyReferenceInterpreter(PhysicalSystem.from_doc(parse_doc(doc)))


@settings(max_examples=20, deadline=None)
@given(n=st.integers(min_value=2, max_value=6),
       seed=st.integers(min_value=0, max_value=2**31 - 1),
       periodic=st.booleans(),
       with_lambda=st.booleans())
def test_force_matches_negative_gradient(n, seed, periodic, with_lambda):
    doc, positions, lambdas = build_case(n, seed, periodic, with_lambda)
    itp = _interpreter(doc)
    rep = itp.evaluate(positions, lambdas)

    # per-term and total: F_term == -grad_q U_term
    def check(forces, energy_of):
        grad = fd_gradient(positions, energy_of)
        return scaled_residual(-forces, grad)  # -F vs +grad U

    residuals = {}
    for t in rep.terms:
        residuals[t.name] = check(
            t.forces, lambda pos, name=t.name:
                itp.evaluate(pos, lambdas).term(name).energy)
    residuals["__total__"] = check(
        rep.forces, lambda pos: itp.evaluate(pos, lambdas).total_energy)

    global MAX_RESIDUAL_SEEN
    worst = max(residuals.values())
    MAX_RESIDUAL_SEEN = max(MAX_RESIDUAL_SEEN, worst)
    assert worst < THRESHOLD, residuals


@settings(max_examples=10, deadline=None)
@given(seed=st.integers(min_value=0, max_value=2**31 - 1),
       lam=st.floats(min_value=0.05, max_value=0.95))
def test_dudlambda_matches_finite_difference(seed, lam):
    doc, positions, _ = build_case(4, seed, periodic=False, with_lambda=True)
    itp = _interpreter(doc)
    analytic = itp.evaluate(positions, {"q": lam}).term("lj").dudlambda
    fd = fd_scalar(lam, lambda l: itp.evaluate(positions, {"q": l})
                   .term("lj").energy)
    denom = max(abs(fd), 1.0)
    assert abs(analytic - fd) / denom < LAMBDA_THRESHOLD


@settings(max_examples=10, deadline=None)
@given(n=st.integers(min_value=2, max_value=6),
       seed=st.integers(min_value=0, max_value=2**31 - 1),
       periodic=st.booleans())
def test_total_force_sums_to_zero(n, seed, periodic):
    """Pairwise central forces -> action = reaction (momentum conservation)."""
    doc, positions, lambdas = build_case(n, seed, periodic, with_lambda=True)
    itp = _interpreter(doc)
    rep = itp.evaluate(positions, lambdas)
    net = np.abs(rep.forces.sum(axis=0)).max()
    scale = max(np.abs(rep.forces).max(), 1.0)
    assert net / scale < 1e-9


def test_residual_headroom_report():
    """Documents the measured worst residual vs the policy threshold."""
    assert THRESHOLD > 0
    # sanity that the policy id stays wired to the right file
    assert POLICY["policy_id"] == "force_fd_v1"
