"""#009: golden corpus. Expected values are computed by INDEPENDENT
implementations inside this file: closed-form scalar math for the dimers
and a naive double-loop scalar oracle (separate code path from the
vectorized kernels) for the cluster. Sources are noted inline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.hir import PhysicalSystem, doc_from_yaml

CORPUS = Path(__file__).resolve().parent
KE = 138.93545764438198  # kJ nm / (mol e^2), CODATA-2018 = OpenMM 8.5.2


def load(name: str):
    doc = doc_from_yaml((CORPUS / f"{name}.yaml").read_text())
    return PhysicalSystem.from_doc(doc)


CLUSTER_POS = np.array([
    [0.31, 0.42, 0.35], [0.68, 0.30, 0.28], [0.41, 0.71, 0.61],
    [0.83, 0.68, 0.91], [0.17, 0.83, 0.87], [0.90, 0.25, 0.60],
    [0.55, 0.50, 0.95], [0.23, 0.15, 0.72],
])


def test_harmonic_diatomic():
    # hand: r = 0.18 nm; U = 500*(0.18-0.15)^2 = 500*0.0009 = 0.45 kJ/mol
    # F_A = 2*500*0.03 = 30 kJ/mol/nm along +x; F_B opposite
    sysm = load("harmonic_diatomic")
    rep = NumPyReferenceInterpreter(sysm).evaluate(
        np.array([[0.0, 0, 0], [0.18, 0, 0]]))
    assert rep.total_energy == pytest.approx(0.45, rel=1e-14)
    assert rep.forces[0] == pytest.approx([30.0, 0, 0], rel=1e-12)
    assert rep.forces[1] == pytest.approx([-30.0, 0, 0], rel=1e-12)


def test_lj_dimer():
    # closed form, computed here with plain math: r = 0.4, sigma = 0.35
    r, s, e = 0.4, 0.35, 0.25
    u_expected = 4.0 * e * ((s / r) ** 12 - (s / r) ** 6)
    dudr = 24.0 * e * (-2.0 * (s / r) ** 12 + (s / r) ** 6) / r
    sysm = load("lj_dimer")
    rep = NumPyReferenceInterpreter(sysm).evaluate(
        np.array([[0.0, 0, 0], [r, 0, 0]]))
    assert rep.total_energy == pytest.approx(u_expected, rel=1e-13)
    assert rep.forces[0][0] == pytest.approx(dudr, rel=1e-12)
    assert rep.forces[1][0] == pytest.approx(-dudr, rel=1e-12)


def _naive_energy(positions, box, charges, k, r0, sigma, eps_on, lam):
    """Independent scalar oracle: plain loops, no vectorization, min image
    by hand. Different code path from the kernels on purpose."""
    n = len(positions)
    bonded = {(i, i + 1) for i in range(n - 1)}
    total = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            d = [positions[j][c] - positions[i][c] for c in range(3)]
            if box is not None:
                for c in range(3):
                    d[c] -= box * round(d[c] / box)
            r = (d[0] ** 2 + d[1] ** 2 + d[2] ** 2) ** 0.5
            if (i, j) in bonded:
                total += k * (r - r0) ** 2
            else:
                epsilon = (1.0 - lam) * 0.0 + lam * eps_on
                sr6 = (sigma / r) ** 6
                total += 4.0 * epsilon * (sr6 * sr6 - sr6)
                total += KE * charges[i] * charges[j] / r
    return total


def test_lj_cluster_lambda_against_naive_oracle():
    sysm = load("lj_cluster_lambda")
    itp = NumPyReferenceInterpreter(sysm)
    charges = sysm.particles.charges_e
    for lam in (0.0, 0.3, 0.5, 0.85, 1.0):
        rep = itp.evaluate(CLUSTER_POS, {"q": lam})
        expected = _naive_energy(CLUSTER_POS, 2.5, charges,
                                 k=600.0, r0=0.3, sigma=0.3, eps_on=0.15,
                                 lam=lam)
        assert rep.total_energy == pytest.approx(expected, rel=1e-12), lam

    # lambda linearity: U(0.5) == (U(0)+U(1))/2, dU/dl == U(1)-U(0)
    u0 = itp.evaluate(CLUSTER_POS, {"q": 0.0}).term("lj").energy
    u1 = itp.evaluate(CLUSTER_POS, {"q": 1.0}).term("lj").energy
    u5 = itp.evaluate(CLUSTER_POS, {"q": 0.5}).term("lj").energy
    assert u5 == pytest.approx(0.5 * (u0 + u1), rel=1e-14)
    dl = itp.evaluate(CLUSTER_POS, {"q": 0.3}).term("lj").dudlambda
    assert dl == pytest.approx(u1 - u0, rel=1e-14)


def test_corpus_files_all_valid():
    for f in sorted(CORPUS.glob("*.yaml")):
        doc = doc_from_yaml(f.read_text())
        assert doc.name
