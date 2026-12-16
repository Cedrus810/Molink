"""Replica graph of frozen auxiliary states (plan Task 5, design §8)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..errors import DomainError, GraphError
from ..operators.auxiliary import AuxiliaryState


@dataclass(frozen=True)
class ReplicaGraph:
    states: tuple[AuxiliaryState, ...]  # states[0] must be the physical state (theta = 0)
    edges: tuple[tuple[int, int], ...]
    graph_version: int

    def __post_init__(self):
        object.__setattr__(self, "states", tuple(self.states))
        object.__setattr__(self, "edges", tuple((int(i), int(j)) for i, j in self.edges))

    @property
    def n_states(self) -> int:
        return len(self.states)

    def validate(self, domain=None) -> None:
        """Connected, contains the physical state at index 0, no self loops / duplicates, theta in ``domain``."""
        k = self.n_states
        if k == 0:
            raise GraphError("HDX-GRAPH-001", "graph has no states")
        if not self.states[0].is_physical:
            raise GraphError("HDX-GRAPH-001", "states[0] must be the physical state (theta = 0)")
        seen = set()
        adj = {i: set() for i in range(k)}
        for i, j in self.edges:
            if not (0 <= i < k and 0 <= j < k):
                raise GraphError("HDX-GRAPH-001", f"edge ({i}, {j}) refers to a state outside 0..{k - 1}")
            if i == j:
                raise GraphError("HDX-GRAPH-001", f"self loop on state {i}")
            e = (min(i, j), max(i, j))
            if e in seen:
                raise GraphError("HDX-GRAPH-001", f"duplicate edge {e}")
            seen.add(e)
            adj[i].add(j)
            adj[j].add(i)
        reach = {0}
        stack = [0]
        while stack:
            for j in adj[stack.pop()]:
                if j not in reach:
                    reach.add(j)
                    stack.append(j)
        if len(reach) != k:
            missing = sorted(set(range(k)) - reach)
            raise GraphError("HDX-GRAPH-001", f"states {missing} are not connected to the physical state")
        ids = [s.state_id for s in self.states]
        if len(set(ids)) != k:
            raise GraphError("HDX-GRAPH-001", f"duplicate state ids {ids}")
        if domain is not None:
            for s in self.states:
                v = domain.violations(s.theta)
                if v:
                    raise DomainError("HDX-DOM-001", f"state {s.state_id}: " + "; ".join(v))

    def matchings(self) -> tuple[tuple[tuple[int, int], ...], ...]:
        """Edge colouring (greedy, in edge order): each colour is a set of pairwise disjoint edges."""
        colours: list[list[tuple[int, int]]] = []
        used: list[set] = []
        for e in self.edges:
            for c, u in zip(colours, used):
                if e[0] not in u and e[1] not in u:
                    c.append(e)
                    u.update(e)
                    break
            else:
                colours.append([e])
                used.append(set(e))
        return tuple(tuple(c) for c in colours)

    def thetas(self) -> np.ndarray:
        return np.array([s.theta for s in self.states], dtype=float)
