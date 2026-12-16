"""Sparse replica graph construction, refinement and freezing (M6, design §8).

Branches start at the physical state theta = 0 and run along candidate directions u (CCA / natural-gradient
output). Initial spacing from the local Fisher distance: consecutive states differ by d with
1/2 d^T G d = kappa (target local KL per edge), i.e. step length kappa-scaled along u. A branch stops at the
feasible-domain boundary. Refinement uses measured edge acceptance: insert the midpoint of an edge whose acceptance
is below ``low``; drop an interior chain node whose two neighbouring edges are both above ``high`` (it is reconnected
across). Every change increments graph_version. Production sampling runs only on a frozen graph (design §8:
不得把持续自适应阶段直接当作固定 Hamiltonian 平衡数据).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..operators.auxiliary import AuxiliaryState, FeasibleDomain
from .graph import ReplicaGraph


def fisher_step(u: np.ndarray, G: np.ndarray, kappa: float) -> np.ndarray:
    """d along u with 1/2 d^T G d = kappa."""
    u = np.asarray(u, float)
    q = float(u @ G @ u)
    if q <= 0.0:
        raise ValueError("direction has zero Fisher length (no overlap information along it)")
    return u * np.sqrt(2.0 * kappa / q)


def build_branch_graph(directions, G: np.ndarray, kappa: float, max_per_branch: int,
                       domain: FeasibleDomain | None = None, cross_edges=(), graph_version: int = 1) -> ReplicaGraph:
    """States: 0 = physical; branch k holds theta = j * step_k, j = 1..max_per_branch (stops at the domain edge).
    Edges: chains from the physical state; ``cross_edges`` = ((branch_a, j_a), (branch_b, j_b)) pairs added as extra
    links between branches (design §8: 少量跨分支边)."""
    G = np.asarray(G, float)
    p = G.shape[0]
    states = [AuxiliaryState(0, np.zeros(p))]
    edges = []
    where: dict[tuple[int, int], int] = {}
    for b, u in enumerate(directions):
        step = fisher_step(u, G, kappa)
        prev = 0
        for j in range(1, max_per_branch + 1):
            th = j * step
            if domain is not None and not domain.contains(th):
                break
            sid = len(states)
            states.append(AuxiliaryState(sid, th))
            edges.append((prev, sid))
            where[(b, j)] = sid
            prev = sid
    for (ba, ja), (bb, jb) in cross_edges:
        if (ba, ja) in where and (bb, jb) in where:
            edges.append((where[(ba, ja)], where[(bb, jb)]))
    g = ReplicaGraph(tuple(states), tuple(edges), graph_version)
    g.validate(domain)
    return g


def refine(graph: ReplicaGraph, acceptance: dict, low: float, high: float,
           domain: FeasibleDomain | None = None) -> ReplicaGraph:
    """New graph (graph_version + 1) after one insert / delete pass; ``acceptance[(i, j)]`` = measured mean
    acceptance of edge (i, j). Thresholds are the caller's (no defaults: design §8 says positions are calibrated by
    measured overlap and acceptance, not by fixed numbers)."""
    if not (0.0 <= low < high <= 1.0):
        raise ValueError("need 0 <= low < high <= 1")
    thetas = {s.state_id: np.array(s.theta) for s in graph.states}
    idx = {s.state_id: k for k, s in enumerate(graph.states)}
    edges = [tuple(e) for e in graph.edges]
    deg = {k: 0 for k in range(graph.n_states)}
    for i, j in edges:
        deg[i] += 1
        deg[j] += 1
    acc = {}
    for (i, j), a in acceptance.items():
        acc[(min(i, j), max(i, j))] = float(a)
    # deletions: interior chain node (degree 2, not physical) with both edges above `high`
    removed = set()
    for k in range(1, graph.n_states):
        if deg[k] != 2 or k in removed:
            continue
        nb = [(i if j == k else j) for i, j in edges if k in (i, j)]
        if all(acc.get((min(k, n), max(k, n)), 0.0) > high for n in nb) and not (set(nb) & removed):
            removed.add(k)
            edges = [e for e in edges if k not in e] + [tuple(sorted(nb))]
    # insertions: midpoint of each surviving low-acceptance edge
    new_states = [s for k, s in enumerate(graph.states) if k not in removed]
    keep = {s.state_id for s in new_states}
    next_id = max(thetas) + 1
    final_edges = []
    for i, j in edges:
        if i in removed or j in removed:
            continue
        a = acc.get((min(i, j), max(i, j)))
        if a is not None and a < low:
            mid = 0.5 * (thetas[graph.states[i].state_id] + thetas[graph.states[j].state_id])
            if domain is None or domain.contains(mid):
                ms = AuxiliaryState(next_id, mid)
                new_states.append(ms)
                final_edges.append(("old", i, "new", next_id))
                final_edges.append(("new", next_id, "old", j))
                next_id += 1
                continue
        final_edges.append(("old", i, "old", j))
    # renumber: state index = position in new_states; physical stays first
    pos = {}
    for n, s in enumerate(new_states):
        pos[("new", s.state_id) if s.state_id >= max(thetas) + 1 else ("old", idx[s.state_id])] = n
    states = tuple(AuxiliaryState(n, s.theta, s.operator_version, s.bias_version) for n, s in enumerate(new_states))
    e2 = tuple(sorted({tuple(sorted((pos[(ta, a)], pos[(tb, b)]))) for ta, a, tb, b in final_edges}))
    g = ReplicaGraph(states, e2, graph.graph_version + 1)
    g.validate(domain)
    return g


@dataclass(frozen=True)
class FrozenGraph:
    """A graph fixed for production: its version, the adaptation history length and why it was frozen."""

    graph: ReplicaGraph
    adapt_rounds: int
    note: str = ""
    history: tuple = field(default=())


def freeze(graph: ReplicaGraph, adapt_rounds: int, note: str = "", history=()) -> FrozenGraph:
    graph.validate()
    return FrozenGraph(graph, int(adapt_rounds), note, tuple(history))
