"""Physical-state effective sample size and exchange diagnostics (M7, design §7, §12).

ESS of a time series from its integrated autocorrelation time with Sokal's automatic window (smallest M with
M >= c * tau_int(M), c = 5 by default as in Sokal 1997 / emcee); ESS = n / (2 tau_int) with tau_int = 1/2 + sum rho.
Per-GPU-hour normalization and the exchange statistics read the runner's output (docs/NOTES_2026-12-15.md §4).
High acceptance or short round trips are diagnostics only (design §8); the physical-state ESS is the target.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def autocorrelation(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float) - np.mean(x)
    n = x.size
    f = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    return acf / acf[0] if acf[0] > 0 else np.zeros(n)


def integrated_time(x: np.ndarray, c: float = 5.0) -> float:
    """tau_int = 1/2 + sum_{t=1}^{M} rho(t), M = first lag with M >= c * tau_int(M)."""
    rho = autocorrelation(x)
    if rho[0] == 0:
        return float("nan")
    taus = 0.5 + np.cumsum(rho[1:])
    for m, tau in enumerate(taus, start=1):
        if m >= c * tau:
            return float(max(tau, 0.5))
    return float(max(taus[-1], 0.5))  # window not reached: series too short, returned value is a lower bound


def ess(x: np.ndarray, c: float = 5.0) -> float:
    n = np.asarray(x).size
    return n / (2.0 * integrated_time(x, c))


def ess_per_gpu_hour(x: np.ndarray, gpu_seconds: float, c: float = 5.0) -> float:
    if gpu_seconds <= 0:
        raise ValueError("gpu_seconds must be positive")
    return ess(x, c) / (gpu_seconds / 3600.0)


def read_exchanges(segment_dirs) -> list[dict]:
    rows = []
    for d in segment_dirs:
        with open(Path(d) / "exchanges.csv") as f:
            for r in csv.DictReader(f):
                rows.append({"iteration": int(r["iteration"]), "i": int(r["state_i"]), "j": int(r["state_j"]),
                             "delta": float(r["delta"]), "accepted": int(r["accepted"])})
    return rows


def edge_acceptance(rows) -> dict:
    out: dict = {}
    for r in rows:
        k = (r["i"], r["j"])
        a, n = out.get(k, (0, 0))
        out[k] = (a + r["accepted"], n + 1)
    return {k: a / n for k, (a, n) in out.items()}


def replica_state_history(phi_csv_paths) -> np.ndarray:
    """(n_iterations, n_replicas) state index of every replica after each exchange, from phi.csv files."""
    rec: dict = {}
    for p in phi_csv_paths:
        with open(p) as f:
            for r in csv.DictReader(f):
                rec.setdefault(int(r["iteration"]), {})[int(r["replica"])] = int(r["state"])
    its = sorted(rec)
    k = max(len(v) for v in rec.values())
    return np.array([[rec[i][r] for r in range(k)] for i in its])


def round_trips(history: np.ndarray, top: int) -> np.ndarray:
    """Per replica: number of completed trips state 0 -> state ``top`` -> state 0."""
    n_rep = history.shape[1]
    trips = np.zeros(n_rep, dtype=int)
    for r in range(n_rep):
        target, seen0 = top, False
        for s in history[:, r]:
            if s == 0 and not seen0:
                seen0, target = True, top
            elif seen0 and s == target:
                if target == top:
                    target = 0
                else:
                    trips[r] += 1
                    target = top
    return trips


def ks_two_sample_effective(a: np.ndarray, b: np.ndarray, n_eff_a: float, n_eff_b: float) -> tuple[float, float]:
    """Two-sample KS statistic of correlated series, p-value from the asymptotic Kolmogorov distribution with the
    effective sizes (n_eff = ESS) instead of the raw lengths. Used for 'physical state of H-DEX vs plain MD' (M6)."""
    from scipy import stats

    a = np.sort(np.asarray(a, float))
    b = np.sort(np.asarray(b, float))
    allv = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, allv, side="right") / a.size
    cdf_b = np.searchsorted(b, allv, side="right") / b.size
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    en = np.sqrt(n_eff_a * n_eff_b / (n_eff_a + n_eff_b))
    p = float(stats.kstwobign.sf(d * en))
    return d, p
