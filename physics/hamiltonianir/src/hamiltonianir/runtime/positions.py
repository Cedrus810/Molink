"""Deterministic default positions for CLI evaluation without an explicit
coordinates file: seeded uniform sampling with minimum-separation rejection
(mirrors tests/helpers.py — same algorithm, documented in README).
"""

from __future__ import annotations

import numpy as np

from hamiltonianir.hir.core import PhysicalSystem

VACUUM_CUBE_NM = 2.5
MIN_DIST_NM = 0.25


def default_positions(system: PhysicalSystem, seed: int = 0) -> np.ndarray:
    n = len(system.particles)
    if system.boundary.mode == "periodic":
        box = system.boundary.box_nm[0]  # cubic sampling cube
    else:
        box = VACUUM_CUBE_NM
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        pos = rng.uniform(0.05, box - 0.05, size=(n, 3))
        d = pos[:, None, :] - pos[None, :, :]
        r = np.linalg.norm(d, axis=-1)
        np.fill_diagonal(r, np.inf)
        if n < 2 or r.min() > MIN_DIST_NM:
            return pos
    raise RuntimeError("could not place particles with min distance")
