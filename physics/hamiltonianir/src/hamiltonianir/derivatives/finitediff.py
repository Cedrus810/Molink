"""Finite-difference gradient checks (#006).

Five-point central stencil: truncation O(h^4). The 3-point stencil was
insufficient near equilibrium geometries with short bond lengths
(sqrt nonlinearity -> large third derivatives); see tolerance policy
calibration notes.

Step rule (construction plan D4): h = cbrt(machine_eps) * max(|q|, scale)
— still the right balance against roundoff for double precision.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

_CBRTEPS = float(np.finfo(np.float64).eps ** (1.0 / 3.0))  # ~6.06e-6


def step_for(q: float, min_scale: float = 0.1) -> float:
    return _CBRTEPS * max(abs(float(q)), min_scale)


def fd_gradient(positions: np.ndarray,
                 energy_fn: Callable[[np.ndarray], float],
                 min_scale: float = 0.1) -> np.ndarray:
    """Five-point central difference of U w.r.t. every coordinate:
    (-f(+2h) + 8 f(+h) - 8 f(-h) + f(-2h)) / (12 h)."""
    positions = np.asarray(positions, dtype=np.float64)
    grad = np.zeros_like(positions)
    for i in range(positions.shape[0]):
        for k in range(positions.shape[1]):
            q = positions[i, k]
            h = step_for(q, min_scale)
            vals = []
            for sign, mult in ((+1, 1), (+1, 2), (-1, 1), (-1, 2)):
                perturbed = positions.copy()
                perturbed[i, k] = q + sign * mult * h
                vals.append(energy_fn(perturbed))
            f1, f2, f_1, f_2 = vals  # f(+h), f(+2h), f(-h), f(-2h)
            grad[i, k] = (-f2 + 8.0 * f1 - 8.0 * f_1 + f_2) / (12.0 * h)
    return grad


def fd_scalar(x: float, f: Callable[[float], float],
              min_scale: float = 1.0, lower: float | None = None,
              upper: float | None = None) -> float:
    """Derivative of a scalar function of one scalar (e.g. lambda) on an
    optional closed domain [lower, upper]. Central difference in the
    interior; at a boundary (stencil would leave the domain, e.g. lambda
    = 0 or 1) the second-order one-sided stencil
    (-3 f(x) + 4 f(x±h) - f(x±2h)) / (±2h), which samples only inside the
    domain. Same O(h^2) truncation order as the central formula."""
    h = step_for(x, min_scale)
    lo = -np.inf if lower is None else lower
    hi = np.inf if upper is None else upper
    if x - h >= lo and x + h <= hi:
        return (f(x + h) - f(x - h)) / (2.0 * h)
    if x - h < lo and x + 2.0 * h <= hi:
        return (-3.0 * f(x) + 4.0 * f(x + h) - f(x + 2.0 * h)) / (2.0 * h)
    if x + h > hi and x - 2.0 * h >= lo:
        return (3.0 * f(x) - 4.0 * f(x - h) + f(x - 2.0 * h)) / (2.0 * h)
    raise ValueError(f"domain [{lower}, {upper}] too narrow for a "
                     f"finite-difference step h={h} at x={x}")


def scaled_residual(analytic: np.ndarray, reference: np.ndarray,
                    floor: float = 1.0) -> float:
    """max |analytic - reference| / max(|reference|_max, floor).

    The floor keeps the metric meaningful when forces are near zero.
    """
    denom = max(float(np.max(np.abs(reference))) if reference.size else 0.0,
                floor)
    return float(np.max(np.abs(analytic - reference)) / denom)
