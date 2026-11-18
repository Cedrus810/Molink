"""Boundary-probe plugin: direct Coulomb under orthorhombic minimum
image, written INDEPENDENTLY of the platform's kernels (own loop, own
constant) so it can serve as a drop-in replacement for a native
electrostatics term and be differentially checked against it.

Callable contract (plugins/schema.py):
    fn(positions, box, params, lambdas) -> (energy, forces)
positions: rows of the declared selection (nm); box: (3,) nm or None;
params: canonical floats; returns (energy kJ/mol, forces kJ/mol/nm).

Minimum-image aware: the admission oracle moves one particle by a full
box length and requires an unchanged energy (HI-PLG-004 otherwise).
"""

import numpy as np

# kJ/mol * nm / e^2 — same physical constant the reference kernel uses,
# typed independently here on purpose (an external plugin cannot be
# assumed to import platform internals).
KE = 138.935456

# This plugin is a drop-in replacement for the m0_demo `coulomb` term,
# whose selection (all_pairs) excludes the two intramolecular O–H
# pairs. Rows are in canonical particle order (H1, H2, O, W), so those
# pairs are (H1, O) = (0, 2) and (H2, O) = (1, 2) — loop order is
# i < j. A real plugin would state its exclusions in its delivery
# document; the differential check against the displaced term is what
# catches a mismatch.
EXCLUDED_PAIRS = {(0, 2), (1, 2)}


def coulomb_minimage_replacement(positions, box, params, lambdas):
    q = np.asarray(positions, dtype=np.float64)
    n = q.shape[0]
    charges = np.array([float(params[f"q{i}"]) for i in range(1, n + 1)])
    if box is not None:
        box = np.asarray(box, dtype=np.float64)

    energy = 0.0
    forces = np.zeros_like(q)
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in EXCLUDED_PAIRS:
                continue
            d = q[j] - q[i]
            if box is not None:
                d = d - box * np.round(d / box)   # minimum image
            r = float(np.linalg.norm(d))
            if r == 0.0:
                raise ValueError("coincident particles")
            pair_e = KE * charges[i] * charges[j] / r
            fij = KE * charges[i] * charges[j] * d / r ** 3
            energy += pair_e
            forces[j] += fij
            forces[i] -= fij
    return energy, forces
