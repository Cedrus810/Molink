"""Tool S (harmonic) analytic reference — the golden anchor for Phase 1.

E(r) = 0.5 * k * sum_i |r_i - r0_i|^2
F_i  = -k * (r_i - r0_i)

Units: kJ/mol, nm (OpenMM convention). No Torch, no OpenMM — pure numpy, so
this file runs anywhere and serves as the physics-gate oracle.
"""

from __future__ import annotations

import numpy as np

DEFAULT_K = 100.0  # kJ/mol/nm^2


def harmonic_energy_forces(pos: np.ndarray, ref: np.ndarray,
                           k: float = DEFAULT_K):
    d = pos - ref
    energy = 0.5 * k * float(np.sum(d * d))  # kJ/mol
    forces = -k * d                          # kJ/mol/nm
    return energy, forces


def check_against_finite_difference(pos: np.ndarray, ref: np.ndarray,
                                    k: float = DEFAULT_K, h: float = 1e-5,
                                    tol: float = 1e-4) -> float:
    """Max |F_fd - F_analytic| per atom; used as a self-test of the oracle."""
    _, forces = harmonic_energy_forces(pos, ref, k)
    fd = np.zeros_like(forces)
    for i in range(pos.shape[0]):
        for a in range(3):
            pp = pos.copy()
            pm = pos.copy()
            pp[i, a] += h
            pm[i, a] -= h
            ep, _ = harmonic_energy_forces(pp, ref, k)
            em, _ = harmonic_energy_forces(pm, ref, k)
            fd[i, a] = -(ep - em) / (2.0 * h)
    return float(np.max(np.abs(fd - forces)))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    pos = rng.normal(size=(64, 3))
    ref = np.zeros((64, 3))
    err = check_against_finite_difference(pos, ref)
    e, f = harmonic_energy_forces(pos, ref)
    print(f"energy = {e:.6f} kJ/mol; max|dF| vs finite diff = {err:.3e}")
    assert err < 1e-4, "analytic forces disagree with finite difference"
    print("oracle self-test OK")
