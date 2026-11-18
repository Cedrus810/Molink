"""Reference kernels for the ADR-005 table operators (vacuum only).

Conventions as in kernels.py: kJ/mol, nm, rad; F = -grad U; non-finite
results raise HI-EVL-002. Expressions are the OpenMM ones verbatim (see
operators/table.py). Gradients are analytic:

- angle (i, j, k), vertex j: a = x_i - x_j, b = x_k - x_j,
  theta = atan2(|a x b|, a.b);
  dtheta/dx_i = -(b^ - cos a^) / (|a| sin), dtheta/dx_k symmetric,
  dtheta/dx_j = -(dtheta/dx_i + dtheta/dx_k).
- torsion (i, j, k, l): r_ij = x_i - x_j, r_kj = x_k - x_j, r_kl = x_k - x_l,
  m = r_ij x r_kj, n = r_kj x r_kl,
  phi = atan2(|r_kj| r_ij.n, m.n)  (IUPAC sign),
  dphi/dx_i = +|r_kj| m / |m|^2,  dphi/dx_l = -|r_kj| n / |n|^2
  (signs for THIS atan2 orientation; checked by FD and OpenMM parity),
  dphi/dx_j = (r_ij.r_kj/|r_kj|^2 - 1) dphi/dx_i - (r_kl.r_kj/|r_kj|^2) dphi/dx_l,
  dphi/dx_k = (r_kl.r_kj/|r_kj|^2 - 1) dphi/dx_l - (r_ij.r_kj/|r_kj|^2) dphi/dx_i
  (Bekker 1996 / GROMACS manual).
"""

from __future__ import annotations

import numpy as np

from hamiltonianir.backends.numpy_ref.kernels import _check_finite

TABLE_KERNEL_OPERATORS = frozenset({"harmonic_bond_table",
                                    "harmonic_angle_table",
                                    "periodic_torsion_table",
                                    "nonbonded_lb_nocutoff"})


def _accumulate(n: int, idx: np.ndarray, per_entry: np.ndarray) -> np.ndarray:
    """forces[n,3] = sum over entries of per_entry rows at idx (bincount:
    fixed order, much faster than np.add.at for large pair counts)."""
    out = np.empty((n, 3))
    for c in range(3):
        out[:, c] = np.bincount(idx, weights=per_entry[:, c], minlength=n)
    return out


def _finish(name: str, energy: float, forces: np.ndarray):
    _check_finite(np.asarray([energy]), f"{name} energy")
    _check_finite(forces, f"{name} forces")
    return energy, forces


def harmonic_bond_table(term, x: np.ndarray):
    i, j = term.indices[:, 0], term.indices[:, 1]
    k, r0 = term.table["k"], term.table["r0"]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        d = x[j] - x[i]
        r = np.linalg.norm(d, axis=1)
        dr = r - r0
        energy = float(np.sum(0.5 * k * dr * dr))
        dudr = k * dr
        f_i = (dudr / r)[:, None] * d          # F_i = +dU/dr * u_ij
    _check_finite(f_i, "harmonic_bond_table dU/dr")
    n = len(x)
    forces = _accumulate(n, i, f_i) - _accumulate(n, j, f_i)
    return _finish("harmonic_bond_table", energy, forces)


def harmonic_angle_table(term, x: np.ndarray):
    i, j, k_ = (term.indices[:, c] for c in range(3))
    kk, theta0 = term.table["k"], term.table["theta0"]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        a = x[i] - x[j]
        b = x[k_] - x[j]
        na = np.linalg.norm(a, axis=1)
        nb = np.linalg.norm(b, axis=1)
        cr = np.linalg.norm(np.cross(a, b), axis=1)
        dot = np.einsum("ij,ij->i", a, b)
        theta = np.arctan2(cr, dot)
        dtheta = theta - theta0
        energy = float(np.sum(0.5 * kk * dtheta * dtheta))
        dudt = kk * dtheta
        ah = a / na[:, None]
        bh = b / nb[:, None]
        cos = np.cos(theta)[:, None]
        sin = np.sin(theta)[:, None]
        g_i = -(bh - cos * ah) / (na[:, None] * sin)
        g_k = -(ah - cos * bh) / (nb[:, None] * sin)
        f_i = -dudt[:, None] * g_i
        f_k = -dudt[:, None] * g_k
    _check_finite(f_i, "harmonic_angle_table gradient")
    _check_finite(f_k, "harmonic_angle_table gradient")
    n = len(x)
    forces = (_accumulate(n, i, f_i) + _accumulate(n, k_, f_k)
              - _accumulate(n, j, f_i + f_k))
    return _finish("harmonic_angle_table", energy, forces)


def periodic_torsion_table(term, x: np.ndarray):
    i, j, k_, l_ = (term.indices[:, c] for c in range(4))
    per = term.table["periodicity"]
    phase = term.table["phase"]
    kk = term.table["k"]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        r_ij = x[i] - x[j]
        r_kj = x[k_] - x[j]
        r_kl = x[k_] - x[l_]
        m = np.cross(r_ij, r_kj)
        nv = np.cross(r_kj, r_kl)
        nkj = np.linalg.norm(r_kj, axis=1)
        phi = np.arctan2(nkj * np.einsum("ij,ij->i", r_ij, nv),
                         np.einsum("ij,ij->i", m, nv))
        energy = float(np.sum(kk * (1.0 + np.cos(per * phi - phase))))
        dudphi = -kk * per * np.sin(per * phi - phase)
        m2 = np.einsum("ij,ij->i", m, m)
        n2 = np.einsum("ij,ij->i", nv, nv)
        g_i = (nkj / m2)[:, None] * m
        g_l = -(nkj / n2)[:, None] * nv
        kj2 = nkj * nkj
        p = (np.einsum("ij,ij->i", r_ij, r_kj) / kj2)[:, None]
        q = (np.einsum("ij,ij->i", r_kl, r_kj) / kj2)[:, None]
        g_j = (p - 1.0) * g_i - q * g_l
        g_k = (q - 1.0) * g_l - p * g_i
        fs = [-dudphi[:, None] * g for g in (g_i, g_j, g_k, g_l)]
    for f in fs:
        _check_finite(f, "periodic_torsion_table gradient")
    n = len(x)
    forces = sum(_accumulate(n, idx, f)
                 for idx, f in zip((i, j, k_, l_), fs))
    return _finish("periodic_torsion_table", energy, forces)


def _lj_coulomb(d, sigma, eps, qq, k_e):
    """Pair energies and F_i (= +dU/dr * u_ij) for LJ + Coulomb."""
    r2 = np.einsum("ij,ij->i", d, d)
    r = np.sqrt(r2)
    s6 = (sigma * sigma / r2) ** 3
    s12 = s6 * s6
    e = 4.0 * eps * (s12 - s6) + k_e * qq / r
    dudr = 24.0 * eps * (-2.0 * s12 + s6) / r - k_e * qq / r2
    return e, (dudr / r)[:, None] * d


def nonbonded_lb_nocutoff(term, x: np.ndarray, charges_e: np.ndarray):
    n = len(x)
    k_e = term.params["coulomb_constant"]
    sig, eps = term.particle_sigma, term.particle_epsilon
    i, j = np.triu_indices(n, k=1)
    exc = term.indices
    if len(exc):
        lo = np.minimum(exc[:, 0], exc[:, 1])
        hi = np.maximum(exc[:, 0], exc[:, 1])
        keep = ~np.isin(i * n + j, lo * n + hi)
        i, j = i[keep], j[keep]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        e_pair, f_pair = _lj_coulomb(x[j] - x[i], 0.5 * (sig[i] + sig[j]),
                                     np.sqrt(eps[i] * eps[j]),
                                     charges_e[i] * charges_e[j], k_e)
        energy = float(np.sum(e_pair))
        forces = _accumulate(n, i, f_pair) - _accumulate(n, j, f_pair)
        if len(exc):
            ei, ej = exc[:, 0], exc[:, 1]
            e_exc, f_exc = _lj_coulomb(x[ej] - x[ei], term.table["sigma"],
                                       term.table["epsilon"],
                                       term.table["charge_product"], k_e)
            energy = energy + float(np.sum(e_exc))
            forces = forces + _accumulate(n, ei, f_exc) \
                - _accumulate(n, ej, f_exc)
    return _finish("nonbonded_lb_nocutoff", energy, forces)


def evaluate_table_term(term, positions: np.ndarray, charges_e: np.ndarray):
    if term.operator == "harmonic_bond_table":
        return harmonic_bond_table(term, positions)
    if term.operator == "harmonic_angle_table":
        return harmonic_angle_table(term, positions)
    if term.operator == "periodic_torsion_table":
        return periodic_torsion_table(term, positions)
    if term.operator == "nonbonded_lb_nocutoff":
        return nonbonded_lb_nocutoff(term, positions, charges_e)
    raise AssertionError(f"no table kernel for operator {term.operator!r}")
