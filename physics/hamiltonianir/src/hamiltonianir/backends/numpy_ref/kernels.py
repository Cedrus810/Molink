"""Reference kernels (#005).

Auditable NumPy implementations. Conventions (docs/semantics.md):
- energies in kJ/mol, forces in kJ/mol/nm, positions in nm,
- F = -grad_q U,
- for a pair with unit vector u_ij = (r_j - r_i)/r pointing i -> j and
  dudr = dU/dr:  F_i = +dudr * u_ij,  F_j = -dudr * u_ij,
- PBC: componentwise minimum image on the pair displacement,
- singularities (r -> 0, overflow) raise HI-EVL-002 instead of returning
  inf/nan.
"""

from __future__ import annotations

import numpy as np

from hamiltonianir.errors import EvaluationError
from hamiltonianir.operators.coulomb import COULOMB_K_KJNM_PER_MOL_E2

_FORCES_ZERO = np.zeros((0, 3))


def _pair_geometry(positions: np.ndarray, pairs: tuple[tuple[int, int], ...],
                   box: np.ndarray | None):
    idx_i = np.fromiter((i for i, _ in pairs), dtype=np.intp, count=len(pairs))
    idx_j = np.fromiter((j for _, j in pairs), dtype=np.intp, count=len(pairs))
    d = positions[idx_j] - positions[idx_i]
    if box is not None:
        d = d - box * np.round(d / box)
    r = np.linalg.norm(d, axis=1)
    return d, r, idx_i, idx_j


def _check_finite(values: np.ndarray, what: str) -> None:
    if not np.all(np.isfinite(values)):
        raise EvaluationError(
            f"{what}: non-finite value encountered (pair distance -> 0 or "
            "overflow; see docs/semantics.md singularity policy)",
            code="HI-EVL-002")


def _scatter(forces: np.ndarray, idx_i, idx_j, f_on_i: np.ndarray) -> None:
    np.add.at(forces, idx_i, f_on_i)
    np.add.at(forces, idx_j, -f_on_i)


def _scattered_forces(positions: np.ndarray, idx_i, idx_j, dudr: np.ndarray,
                      u_ij: np.ndarray, what: str) -> np.ndarray:
    """Per-particle forces from pair dU/dr; finite pair terms can still
    overflow in the product or when several pairs add onto one particle,
    so the scattered result is checked too."""
    forces = np.zeros_like(positions)
    with np.errstate(over="ignore", invalid="ignore"):
        _scatter(forces, idx_i, idx_j, dudr[:, None] * u_ij)
    _check_finite(forces, f"{what} forces")
    return forces


def harmonic_bond(positions: np.ndarray, pairs, k: float, r0: float,
                  box: np.ndarray | None):
    d, r, ii, jj = _pair_geometry(positions, pairs, box)
    dr = r - r0
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        energy = float(np.sum(k * dr * dr))
        u_ij = d / r[:, None]
        dudr = 2.0 * k * dr
    _check_finite(u_ij, "harmonic_bond")
    _check_finite(np.asarray([energy]), "harmonic_bond energy")
    _check_finite(dudr, "harmonic_bond dU/dr")
    return energy, _scattered_forces(positions, ii, jj, dudr, u_ij,
                                     "harmonic_bond")


def lennard_jones(positions: np.ndarray, pairs, sigma: float, epsilon: float,
                  box: np.ndarray | None):
    d, r, ii, jj = _pair_geometry(positions, pairs, box)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        s6 = (sigma / r) ** 6
        s12 = s6 * s6
        energy = float(np.sum(4.0 * epsilon * (s12 - s6)))
        # dU/dr = 24 eps (-2 sigma^12 / r^13 + sigma^6 / r^7)
        dudr = 24.0 * epsilon * (-2.0 * s12 + s6) / r
        u_ij = d / r[:, None]
    _check_finite(u_ij, "lennard_jones")
    _check_finite(np.asarray([energy]), "lennard_jones energy")
    _check_finite(dudr, "lennard_jones dU/dr")
    return energy, _scattered_forces(positions, ii, jj, dudr, u_ij,
                                     "lennard_jones")


def coulomb_direct(positions: np.ndarray, pairs, charges_e: np.ndarray,
                   box: np.ndarray | None):
    d, r, ii, jj = _pair_geometry(positions, pairs, box)
    qq = charges_e[ii] * charges_e[jj]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        energy = float(np.sum(COULOMB_K_KJNM_PER_MOL_E2 * qq / r))
        dudr = -COULOMB_K_KJNM_PER_MOL_E2 * qq / (r * r)
        u_ij = d / r[:, None]
    _check_finite(u_ij, "coulomb_direct")
    _check_finite(np.asarray([energy]), "coulomb_direct energy")
    _check_finite(dudr, "coulomb_direct dU/dr")
    return energy, _scattered_forces(positions, ii, jj, dudr, u_ij,
                                     "coulomb_direct")


def evaluate_bound_term(term, positions: np.ndarray, box: np.ndarray | None,
                        charges_e: np.ndarray):
    """Dispatch on the operator name; returns (energy, forces)."""
    if term.indices is not None:  # ADR-005 table operator
        from hamiltonianir.backends.numpy_ref.table_kernels import (
            evaluate_table_term,
        )
        return evaluate_table_term(term, positions, charges_e)
    return evaluate_kernel(term.operator, term.pairs, term.params,
                           positions, box, charges_e)


def evaluate_kernel(operator: str, pairs, params: dict,
                    positions: np.ndarray, box: np.ndarray | None,
                    charges_e: np.ndarray):
    """Dispatch one pair-kernel by operator name. The single numeric path:
    evaluate_bound_term delegates here, and the MIR executor calls it
    directly with graph-declared operators/params."""
    if operator == "harmonic_bond":
        return harmonic_bond(positions, pairs, params["k"], params["r0"],
                             box)
    if operator == "lennard_jones":
        return lennard_jones(positions, pairs, params["sigma"],
                             params["epsilon"], box)
    if operator == "coulomb_direct":
        return coulomb_direct(positions, pairs, charges_e, box)
    raise AssertionError(f"no kernel for operator {operator!r}")
