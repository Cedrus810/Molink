"""Task 4a: direct-Ewald oracle vs the Task 2 polarization identity on OpenMM PME (synthetic point charges).

Threshold = the System's ewaldErrorTolerance delta: |dE| <= delta |X|, max|dF| <= delta max|F|.
Measured (experiments/2026-12-15_task4a_oracle/probe.log): delta = 5e-4 -> |dE| 2.0e-3 (|X| 388), max|dF| 7.9e-2
(max|F| 1975); delta = 1e-7 -> 1.3e-7 and 6.0e-5. Dropping the background term errs by C pi Q_P Q_L / (V alpha^2) = 2.34
(delta 5e-4) / 1.05 (delta 1e-7).
"""

from __future__ import annotations

import numpy as np
import pytest

from hdex.ir.groups import GroupMap
from hdex.pme.oracle_ewald import COULOMB, ewald_cross
from hdex.pme.polarization import elec_block_reference, pme_parameters_in_context
from synth import make_synthetic

KMAX = 20  # exp(-k^2/4 alpha^2) < 1e-30 beyond n = 20 for alpha <= 4 /nm, L = 3 nm


def _case(qp, ql, tol, periodic_exc=False):
    s, x, box, ag, excl = make_synthetic(q_p=qp, q_l=ql, tol=tol)
    s.getForce(0).setExceptionsUsePeriodicBoundaryConditions(periodic_exc)
    g = GroupMap(("P", "L", "R"), ag)
    alpha = pme_parameters_in_context(s)[0]
    e_pme, f_pme = elec_block_reference(s, g, "P", "L", x, box)
    q = np.array([s.getForce(0).getParticleParameters(i)[0]._value for i in range(s.getNumParticles())])
    qa, qb = np.where(ag == 0, q, 0.0), np.where(ag == 1, q, 0.0)
    return s, x, box, excl, alpha, qa, qb, e_pme, f_pme


@pytest.mark.parametrize("qp,ql", [(1.0, -1.0), (0.0, 0.0), (1.0, 0.0)], ids=["P+1_L-1", "neutral", "net+1"])
@pytest.mark.parametrize("tol", [5e-4, 1e-7])
def test_oracle_matches_pme(qp, ql, tol):
    s, x, box, excl, alpha, qa, qb, e_pme, f_pme = _case(qp, ql, tol)
    e_or, f_or = ewald_cross(x, box, qa, qb, alpha, KMAX, 1.0, excl)
    assert abs(e_pme - e_or) <= tol * abs(e_or), (e_pme, e_or)
    assert np.abs(f_pme - f_or).max() <= tol * np.abs(f_or).max()


def test_background_cross_term():
    """Non-neutral P, L: the oracle without background misses exactly -C pi Q_P Q_L / (V alpha^2)."""
    tol = 1e-7
    s, x, box, excl, alpha, qa, qb, e_pme, f_pme = _case(1.0, -1.0, tol)
    e_nb, _ = ewald_cross(x, box, qa, qb, alpha, KMAX, 1.0, excl, background=False)
    vol = abs(np.linalg.det(box))
    expected = -COULOMB * np.pi * qa.sum() * qb.sum() / (vol * alpha**2)
    assert abs(expected) > 1.0
    assert abs((e_pme - e_nb) - expected) <= tol * abs(e_pme)
    assert abs(e_pme - e_nb) > 1e3 * tol * abs(e_pme)  # dropping the background is detected


@pytest.mark.parametrize("periodic", [False, True])
def test_excluded_pair_image_convention(periodic):
    """OpenMM uses the raw displacement for excluded pairs unless exceptionsUsePeriodic; the synthetic excluded
    pairs span the box, so the convention matters here."""
    tol = 1e-7
    s, x, box, excl, alpha, qa, qb, e_pme, f_pme = _case(1.0, -1.0, tol, periodic_exc=periodic)
    e_ok, _ = ewald_cross(x, box, qa, qb, alpha, KMAX, 1.0, excl, excluded_minimum_image=periodic)
    e_bad, _ = ewald_cross(x, box, qa, qb, alpha, KMAX, 1.0, excl, excluded_minimum_image=not periodic)
    assert abs(e_pme - e_ok) <= tol * abs(e_ok)
    assert abs(e_pme - e_bad) > 1e3 * tol * abs(e_ok)
