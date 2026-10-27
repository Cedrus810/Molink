"""Anchor 2: small fixed-shape descriptor MLP — the golden oracle for Phase 2
(CONSTRUCTION_PLAN W12-W13, HANDOFF T5).

Physics shape: per-atom descriptor from distances to K=8 fixed reference
points -> MLP 8x32x32x1 (tanh) -> per-atom energy e_i; E = sum_i e_i (kJ/mol),
F_i = -dE/dx_i. Fixed seeded weights => deterministic golden values.

Three independent implementations cross-checked here and in
tests/test_mlp_anchor.py:
  1. numpy analytic forward+backward (hand-written VJP — the thing Phase 2
     will reproduce natively),
  2. torch autograd (the "framework" ground truth),
  3. central finite differences (numerical truth, loose tolerance).

Random weights are fixed (seed 20261025): values meaningless, gradients and
shapes are what matter.
"""

from __future__ import annotations

import numpy as np

SEED = 20261025
K = 8           # descriptor dimension: distances to K reference points
HIDDEN = 32
EPS = 1e-12     # distance guard
BOX_NM = 2.17   # matching water_1k workload scale


def _init_weights(seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    def glorot(fan_in, fan_out):
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        return rng.uniform(-limit, limit, size=(fan_in, fan_out))
    return {
        "ref_points": rng.uniform(0.0, BOX_NM, size=(K, 3)),
        "W1": glorot(K, HIDDEN), "b1": rng.normal(0, 0.01, size=HIDDEN),
        "W2": glorot(HIDDEN, HIDDEN), "b2": rng.normal(0, 0.01, size=HIDDEN),
        "W3": glorot(HIDDEN, 1), "b3": rng.normal(0, 0.01, size=1),
    }


_W = None


def weights() -> dict:
    global _W
    if _W is None:
        _W = _init_weights()
    return _W


def _descriptors(pos: np.ndarray, w: dict) -> tuple:
    """pos (N,3) -> feats (N,K), dvec (N,K,3) for backward."""
    diff = pos[:, None, :] - w["ref_points"][None, :, :]      # (N,K,3)
    d = np.sqrt((diff * diff).sum(-1) + EPS)                  # (N,K)
    return d, diff


def _mlp_forward(feats: np.ndarray, w: dict) -> tuple:
    h1 = np.tanh(feats @ w["W1"] + w["b1"])
    h2 = np.tanh(h1 @ w["W2"] + w["b2"])
    e_i = (h2 @ w["W3"] + w["b3"]).squeeze(-1)                # (N,)
    return e_i, (h1, h2)


def energy_forces_numpy(pos: np.ndarray) -> tuple:
    """Analytic VJP by hand. pos (N,3) nm -> (E kJ/mol, F (N,3) kJ/mol/nm)."""
    w = weights()
    d, diff = _descriptors(pos, w)
    e_i, (h1, h2) = _mlp_forward(d, w)
    energy = float(e_i.sum())

    # backward
    de_i = np.ones_like(e_i)                                   # dE/de_i = 1
    dh2 = de_i[:, None] * w["W3"].squeeze(-1)[None, :]         # (N,H)
    dh1 = (dh2 * (1.0 - h2 * h2)) @ w["W2"].T
    dd = (dh1 * (1.0 - h1 * h1)) @ w["W1"].T                   # (N,K) dE/d(d_ik)

    # chain through d = |x - c| : d(d)/dx = (x - c)/d
    coef = dd / d                                              # (N,K)
    forces = -np.einsum("nk,nkc->nc", coef, diff)              # kJ/mol/nm
    return energy, forces


def energy_forces_torch(pos: np.ndarray):
    """Same network via torch autograd. Returns (E float, F (N,3) np.float64)."""
    import torch
    w = weights()
    t = torch.tensor(pos, dtype=torch.float64, requires_grad=True)
    ref = torch.tensor(w["ref_points"], dtype=torch.float64)
    d = torch.sqrt(((t[:, None, :] - ref[None]) ** 2).sum(-1) + EPS)
    h1 = torch.tanh(d @ torch.tensor(w["W1"]) + torch.tensor(w["b1"]))
    h2 = torch.tanh(h1 @ torch.tensor(w["W2"]) + torch.tensor(w["b2"]))
    e = (h2 @ torch.tensor(w["W3"]) + torch.tensor(w["b3"])).sum()
    e.backward()
    return float(e.detach()), -t.grad.detach().numpy()  # F = -dE/dx


def check_against_finite_difference(pos: np.ndarray, h: float = 1e-5,
                                    tol: float = 1e-4) -> float:
    """Max per-component mismatch between analytic and central-difference
    forces, relative to the largest force component."""
    _, f_analytic = energy_forces_numpy(pos)
    fd = np.zeros_like(f_analytic)
    for i in range(pos.shape[0]):
        for a in range(3):
            pp = pos.copy(); pm = pos.copy()
            pp[i, a] += h; pm[i, a] -= h
            ep, _ = energy_forces_numpy(pp)
            em, _ = energy_forces_numpy(pm)
            fd[i, a] = -(ep - em) / (2.0 * h)
    denom = max(float(np.max(np.abs(f_analytic))), 1e-30)
    return float(np.max(np.abs(fd - f_analytic)) / denom)


def random_config(n_atoms: int = 24, seed: int = 7) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0.05, BOX_NM - 0.05, size=(n_atoms, 3))


if __name__ == "__main__":
    pos = random_config()
    e_np, f_np = energy_forces_numpy(pos)
    e_t, f_t = energy_forces_torch(pos)
    print(f"E(numpy) = {e_np:.9f} kJ/mol ; E(torch) = {e_t:.9f}")
    assert abs(e_np - e_t) < 1e-9 * max(1.0, abs(e_np)), "numpy vs torch energy mismatch"
    rel_f = np.max(np.abs(f_np - f_t)) / max(float(np.max(np.abs(f_np))), 1e-30)
    print(f"max |F_numpy - F_torch| / scale = {rel_f:.3e}")
    assert rel_f < 1e-9, "numpy vs torch force mismatch"
    fd_err = check_against_finite_difference(pos)
    print(f"analytic vs finite difference (relative) = {fd_err:.3e}")
    assert fd_err < 1e-5, "analytic forces disagree with finite differences"
    print("anchor 2 self-test OK (numpy == torch == FD)")
