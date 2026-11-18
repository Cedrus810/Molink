"""Demo plugin: Gaussian pair bias — a CV-like restraint on an internal
distance, i.e. exactly the kind of "strange thing a biologist wrote" the
chassis is built to admit (ADR-004 first example).

    U(r) = k * exp(-(r - r0)^2 / (2 w^2)),   r = |q1 - q0|

over the declared 2-atom selection. Analytic forces. Canonical units in,
canonical units out (kJ/mol, nm); minimum image under PBC.

This file is the reference for the admission callable contract:
    fn(positions, box, params, lambdas) -> (energy, forces)
where positions contains ONLY the declared selection's rows.
"""

from __future__ import annotations

import numpy as np


def gaussian_pair_bias(positions, box, params, lambdas):
    q = np.asarray(positions, dtype=np.float64)
    r_vec = q[1] - q[0]
    if box is not None:
        r_vec = r_vec - np.asarray(box, dtype=np.float64) * \
            np.round(r_vec / np.asarray(box, dtype=np.float64))
    r = float(np.linalg.norm(r_vec))

    k = float(params["k"])
    r0 = float(params["r0"])
    w = float(params["w"])

    x = (r - r0) / w
    gauss = np.exp(-0.5 * x * x)
    energy = k * gauss

    # dU/dr = -k * (r - r0)/w^2 * exp(...)
    dUdr = -k * (r - r0) / (w * w) * gauss
    if r > 0.0:
        rhat = r_vec / r
    else:
        rhat = np.zeros(3)
    f1 = -dUdr * rhat          # force on atom 1 (F = -dU/dr * dr/dq)
    f0 = +dUdr * rhat          # force on atom 0
    forces = np.stack([f0, f1])
    return energy, forces
