"""Exchange cost and the matching-edge exchange step (plan Task 5, design §4).

Same temperature, linear family U_theta = U_0 + theta^T Phi:

    Delta_ij = beta [U_i(x_j) + U_j(x_i) - U_i(x_i) - U_j(x_j)] = beta (theta_i - theta_j)^T [Phi(x_j) - Phi(x_i)]

where x_i is the configuration currently in state i. Accept with probability min(1, exp(-Delta_ij)).
Proposals: one colour class (a set of disjoint edges) per sweep, chosen with the RNG independently of the
configurations, so every proposal is symmetric (no Hastings ratio needed; asymmetric proposals are not done in
phase 1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .graph import ReplicaGraph


def log_acceptance(theta_i, theta_j, phi_xi, phi_xj, beta: float) -> float:
    """Delta_ij (the exchange cost); acceptance probability is min(1, exp(-Delta_ij))."""
    ti = np.asarray(theta_i, float)
    tj = np.asarray(theta_j, float)
    return float(beta * np.dot(ti - tj, np.asarray(phi_xj, float) - np.asarray(phi_xi, float)))


def accept(delta: float, u: float) -> bool:
    """Metropolis test with a uniform u in [0, 1)."""
    return delta <= 0.0 or u < math.exp(-delta)


def propose_matching(graph: ReplicaGraph, rng: np.random.Generator, sweep: int) -> list[tuple[int, int]]:
    """Disjoint edges to attempt in this sweep: a colour class drawn uniformly by ``rng`` (``sweep`` is recorded by
    the caller; the draw does not depend on configurations, so proposals are symmetric)."""
    colours = graph.matchings()
    if not colours:
        return []
    return list(colours[int(rng.integers(len(colours)))])


@dataclass(frozen=True)
class ExchangeRecord:
    iteration: int
    state_i: int
    state_j: int
    delta: float
    accepted: bool


def exchange_step(graph: ReplicaGraph, state_of_replica: np.ndarray, phi_of_replica: np.ndarray, beta: float,
                  rng: np.random.Generator, iteration: int) -> list[ExchangeRecord]:
    """Attempt the proposed swaps; ``state_of_replica`` (int[K]) is updated in place.

    phi_of_replica[r] = Phi(x_r) on replica r's own coordinates (one evaluation per replica per sweep).
    """
    thetas = graph.thetas()
    replica_in = np.empty_like(state_of_replica)
    replica_in[state_of_replica] = np.arange(state_of_replica.size)
    out = []
    for i, j in propose_matching(graph, rng, iteration):
        ri, rj = replica_in[i], replica_in[j]
        delta = log_acceptance(thetas[i], thetas[j], phi_of_replica[ri], phi_of_replica[rj], beta)
        ok = accept(delta, float(rng.random()))
        if ok:
            state_of_replica[ri], state_of_replica[rj] = j, i
            replica_in[i], replica_in[j] = rj, ri
        out.append(ExchangeRecord(iteration, i, j, delta, ok))
    return out
