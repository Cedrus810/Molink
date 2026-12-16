"""NumPy mirror of the GPU module vs OpenMM Reference (polarization identity), float64.

Measured 2026-12-15: cubic <= 1.2e-11 kJ/mol, forces <= 8e-13 (numpy_mirror.log); skewed triclinic synthetic box:
force 2.8e-8 on max|F| 195 (1.4e-10 relative). Threshold 1e-8 relative (float64 summation-order noise; a convention
error is >= 1e-3 relative, e.g. the wrong excluded-pair image below).
"""

from __future__ import annotations

import numpy as np
import pytest

from hdex.ir.groups import GroupMap
from hdex.operators.reference import coulomb_constant
from hdex.pme.cross_pme import cross_pair_inputs
from hdex.pme.cross_pme_numpy import cross_pme
from hdex.pme.polarization import elec_block_reference, pme_parameters_in_context
from synth import TRICLINIC, make_synthetic

REL = 1e-8


@pytest.mark.parametrize("periodic_exc", [False, True], ids=["excl_raw", "excl_periodic"])
@pytest.mark.parametrize("triclinic", [False, True], ids=["cubic", "triclinic"])
def test_mirror_matches_reference(periodic_exc, triclinic):
    s, x, box, ag, _ = make_synthetic(q_p=1.0, q_l=-1.0, tol=5e-4, box=TRICLINIC if triclinic else None)
    s.getForce(0).setExceptionsUsePeriodicBoundaryConditions(periodic_exc)
    g = GroupMap(("P", "L", "R"), ag)
    pme = pme_parameters_in_context(s)
    x_ref, f_ref = elec_block_reference(s, g, "P", "L", x, box, pme_params=pme)
    a, b, q, excl = cross_pair_inputs(s, ag, 0, 1)
    e, f = cross_pme(x, box, q, a, b, pme[0], pme[1:], 1.0, excl, coulomb_constant(), excluded_minimum_image=periodic_exc)
    assert abs(e - x_ref) <= REL * abs(x_ref), (e, x_ref)
    assert np.abs(f - f_ref).max() <= REL * np.abs(f_ref).max()
    e_bad, _ = cross_pme(x, box, q, a, b, pme[0], pme[1:], 1.0, excl, coulomb_constant(),
                         excluded_minimum_image=not periodic_exc)
    assert abs(e_bad - x_ref) > 1e2 * REL * abs(x_ref)  # the convention matters for these pairs
