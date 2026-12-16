"""Independent oracle: cross block q_a^T K_Ewald q_b by direct Ewald summation (plan Task 4a).

Pure NumPy, does not import any other hdex module or OpenMM. Small systems only (tens to hundreds of charges),
orthorhombic box, real-space cutoff <= half the shortest box edge (minimum image).

For disjoint groups a, b (each pair (i in a, j in b) counted once):

  q_a^T K q_b = C [ sum_{i,j not excluded, r_ij < rcut} q_i q_j erfc(alpha r_ij) / r_ij
                  - sum_{i,j excluded}                  q_i q_j erf(alpha r_ij) / r_ij
                  + (4 pi / V) sum_{k != 0, |n_d| <= kmax} exp(-k^2 / 4 alpha^2) / k^2 Re[S_a(k) S_b(k)^*]
                  - pi Q_a Q_b / (V alpha^2) ]                       (neutralizing background cross term)

with S_x(k) = sum_{i in x} q_i exp(i k . r_i), k = 2 pi (n_x/L_x, n_y/L_y, n_z/L_z). The self term does not appear
in a cross block. ``background=False`` drops the last term (used to show it is there).

Excluded pairs: OpenMM (Reference, 8.5.2) evaluates the excluded-pair correction with the raw displacement when
``NonbondedForce.getExceptionsUsePeriodicBoundaryConditions()`` is False (the default) and with the minimum image when
it is True (found 2026-12-15, experiments/2026-12-15_task4a_oracle/debug2.py). ``excluded_minimum_image`` mirrors that
flag. For real molecules (bonded pairs, molecules kept whole) both give the same distance.
"""

from __future__ import annotations

from math import erf, erfc, exp, pi, sqrt
from typing import Sequence

import numpy as np

COULOMB = 138.93545764438198  # OpenMM ONE_4PI_EPS0 (kJ nm / mol / e^2), read from OpenMM 8.5.2 on 2026-12-15


def ewald_cross(positions_nm, box_nm, q_a, q_b, alpha_nm_inv: float, kmax: int, rcut_nm: float,
                excluded_pairs: Sequence[tuple[int, int]], coulomb: float = COULOMB, background: bool = True,
                excluded_minimum_image: bool = False) -> tuple[float, np.ndarray]:
    x = np.asarray(positions_nm, float)
    n = x.shape[0]
    box = np.asarray(box_nm, float)
    if box.shape == (3, 3):
        if np.any(np.abs(box - np.diag(np.diag(box))) > 0):
            raise ValueError("orthorhombic boxes only")
        L = np.diag(box).copy()
    else:
        L = box.reshape(3).copy()
    if rcut_nm > 0.5 * L.min():
        raise ValueError("rcut must not exceed half the shortest box edge (minimum image)")
    q_a = np.asarray(q_a, float)
    q_b = np.asarray(q_b, float)
    ia = np.flatnonzero(q_a != 0.0)
    ib = np.flatnonzero(q_b != 0.0)
    if np.intersect1d(ia, ib).size:
        raise ValueError("groups a and b must be disjoint")
    V = float(np.prod(L))
    a = float(alpha_nm_inv)
    energy = 0.0
    forces = np.zeros((n, 3))
    excl = {(min(i, j), max(i, j)) for i, j in excluded_pairs}

    # real space and excluded-pair correction (pairs i in a, j in b)
    for i in ia:
        d_raw = x[ib] - x[i]
        d_min = d_raw - L * np.round(d_raw / L)
        r_raw = np.linalg.norm(d_raw, axis=1)
        r_min = np.linalg.norm(d_min, axis=1)
        for jj, j in enumerate(ib):
            qq = q_a[i] * q_b[j]
            if (min(i, j), max(i, j)) in excl:
                d = d_min if excluded_minimum_image else d_raw
                rij = r_min[jj] if excluded_minimum_image else r_raw[jj]
                e = -erf(a * rij) / rij
                # d/dr [-erf(ar)/r] = erf(ar)/r^2 - 2a/sqrt(pi) exp(-a^2 r^2)/r
                de = erf(a * rij) / rij**2 - 2 * a / sqrt(pi) * exp(-a * a * rij * rij) / rij
            elif r_min[jj] < rcut_nm:
                d, rij = d_min, r_min[jj]
                e = erfc(a * rij) / rij
                de = -erfc(a * rij) / rij**2 - 2 * a / sqrt(pi) * exp(-a * a * rij * rij) / rij
            else:
                continue
            energy += coulomb * qq * e
            fvec = -coulomb * qq * de * d[jj] / rij  # force on j
            forces[j] += fvec
            forces[i] -= fvec

    # reciprocal space
    rng = np.arange(-kmax, kmax + 1)
    nx, ny, nz = np.meshgrid(rng, rng, rng, indexing="ij")
    nvec = np.stack([nx.ravel(), ny.ravel(), nz.ravel()], axis=1)
    nvec = nvec[np.any(nvec != 0, axis=1)]
    k = 2 * pi * nvec / L
    k2 = np.sum(k * k, axis=1)
    g = (4 * pi / V) * np.exp(-k2 / (4 * a * a)) / k2  # (nk,)
    ph_a = np.exp(1j * (x[ia] @ k.T))  # (na, nk)
    ph_b = np.exp(1j * (x[ib] @ k.T))
    s_a = q_a[ia] @ ph_a
    s_b = q_b[ib] @ ph_b
    energy += coulomb * float(np.sum(g * np.real(s_a * np.conj(s_b))))
    # F_i (i in a) = C sum_k g k q_i Im[e^{ik r_i} S_b^*]
    forces[ia] += coulomb * (q_a[ia, None] * np.imag(ph_a * np.conj(s_b)[None, :])) @ (g[:, None] * k)
    forces[ib] += coulomb * (q_b[ib, None] * np.imag(ph_b * np.conj(s_a)[None, :])) @ (g[:, None] * k)

    if background:
        energy += -coulomb * pi * q_a.sum() * q_b.sum() / (V * a * a)
    return energy, forces
