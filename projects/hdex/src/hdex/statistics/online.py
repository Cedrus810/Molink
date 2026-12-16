"""Online mean / covariance (M4, design §5, §10): numerically stable, mergeable batches.

Welford update per sample, Chan et al. pairwise merge for batches (device-side partial sums can be merged here).
Joint statistics of (Phi, s) are kept as one block vector so Cov(Phi), Cov(Phi, s), Cov(s) come from one pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class OnlineMoments:
    dim: int
    n: int = 0
    mean: np.ndarray = field(default=None)
    m2: np.ndarray = field(default=None)  # sum of outer products of deviations

    def __post_init__(self):
        if self.mean is None:
            self.mean = np.zeros(self.dim)
        if self.m2 is None:
            self.m2 = np.zeros((self.dim, self.dim))

    def add(self, x) -> None:
        x = np.asarray(x, float)
        if x.ndim == 1:
            x = x[None, :]
        self.merge(OnlineMoments.from_batch(x))

    @classmethod
    def from_batch(cls, x) -> "OnlineMoments":
        x = np.asarray(x, float)
        if x.ndim != 2:
            raise ValueError("batch must be (n, dim)")
        n = x.shape[0]
        mean = x.mean(axis=0) if n else np.zeros(x.shape[1])
        d = x - mean
        return cls(x.shape[1], n, mean, d.T @ d)

    def merge(self, other: "OnlineMoments") -> None:
        if other.dim != self.dim:
            raise ValueError("dimension mismatch")
        if other.n == 0:
            return
        if self.n == 0:
            self.n, self.mean, self.m2 = other.n, other.mean.copy(), other.m2.copy()
            return
        n = self.n + other.n
        delta = other.mean - self.mean
        self.mean = self.mean + delta * (other.n / n)
        self.m2 = self.m2 + other.m2 + np.outer(delta, delta) * (self.n * other.n / n)
        self.n = n

    def cov(self, ddof: int = 1) -> np.ndarray:
        if self.n - ddof <= 0:
            raise ValueError(f"need more than {ddof} samples, have {self.n}")
        return self.m2 / (self.n - ddof)


class JointMoments:
    """Moments of the concatenated vector (Phi, s); blocks returned separately."""

    def __init__(self, n_phi: int, n_s: int):
        self.n_phi, self.n_s = n_phi, n_s
        self.m = OnlineMoments(n_phi + n_s)

    def add(self, phi, s) -> None:
        phi = np.atleast_2d(np.asarray(phi, float))
        s = np.atleast_2d(np.asarray(s, float))
        self.m.add(np.hstack([phi, s]))

    @property
    def n(self) -> int:
        return self.m.n

    def blocks(self, ddof: int = 1):
        """(C = Cov(Phi), B = Cov(Phi, s), D = Cov(s))."""
        c = self.m.cov(ddof)
        p = self.n_phi
        return c[:p, :p], c[:p, p:], c[p:, p:]
