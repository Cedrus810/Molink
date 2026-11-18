"""MIR: computation DAG over bound energy terms (M3, research plan WP3).

The MIR is an explicit node graph between HIR (physics) and execution:
- PairKernelNode: one energy term bound to its pairs + parameters (the
  unit the NumPy kernels and OpenMM adapter both execute);
- LambdaMixNode: endpoint mixtures of child nodes at a lambda value;
- AccumulateNode: fixed-order sum producing total energy/forces.
- TableKernelNode (ADR-005): one table-operator term; the per-entry
  parameters are summarized by a content digest in the exported graph.

Nodes carry their dependencies; the graph is constructed from the same
bound terms the backends consume, so "same model, explicit computation"
is inspectable and passable. Nodes are frozen dataclasses identified by
stable node ids (content-derived).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from hamiltonianir.backends.numpy_ref.report import EnergyReport
from hamiltonianir.hir.core import PhysicalSystem
from hamiltonianir.operators import get_operator


@dataclass(frozen=True)
class PairKernelNode:
    node_id: str
    term_name: str
    operator: str
    pairs: tuple[tuple[int, int], ...]
    params: dict[str, float]
    expression: str
    differentiability: str
    assumptions: tuple[str, ...]


@dataclass(frozen=True)
class LambdaMixNode:
    node_id: str
    term_name: str
    lambda_name: str
    children: tuple[str, str]  # (endpoint_a node_id, endpoint_b node_id)


@dataclass(frozen=True)
class TableKernelNode:
    node_id: str
    term_name: str
    operator: str
    n_entries: int
    params: dict[str, float]
    table_digest: str  # sha256 over indices, columns, per-particle arrays
    expression: str
    differentiability: str
    assumptions: tuple[str, ...]
    bound: Any = field(default=None, compare=False, repr=False)


def _table_digest(bound) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(bound.indices, dtype=np.int64).tobytes())
    for name in sorted(bound.table):
        h.update(name.encode())
        h.update(np.ascontiguousarray(bound.table[name],
                                      dtype=np.float64).tobytes())
    for arr in (bound.particle_sigma, bound.particle_epsilon):
        if arr is not None:
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class AccumulateNode:
    node_id: str
    inputs: tuple[str, ...]  # term result keys, declaration order


def _nid(prefix: str, payload: object) -> str:
    raw = json.dumps(payload, sort_keys=True, default=repr)
    return f"{prefix}_{hashlib.sha256(raw.encode()).hexdigest()[:12]}"


@dataclass
class MIRGraph:
    pair_kernels: list[PairKernelNode] = field(default_factory=list)
    lambda_mixes: list[LambdaMixNode] = field(default_factory=list)
    table_kernels: list[TableKernelNode] = field(default_factory=list)
    accumulate: AccumulateNode | None = None

    def node_ids(self) -> list[str]:
        ids = [k.node_id for k in self.pair_kernels]
        ids += [m.node_id for m in self.lambda_mixes]
        ids += [t.node_id for t in self.table_kernels]
        if self.accumulate:
            ids.append(self.accumulate.node_id)
        return ids

    def to_json_dict(self) -> dict:
        return {
            "pair_kernels": [
                {"node_id": k.node_id, "term_name": k.term_name,
                 "operator": k.operator, "n_pairs": len(k.pairs),
                 "params": k.params, "expression": k.expression,
                 "differentiability": k.differentiability,
                 "assumptions": list(k.assumptions)}
                for k in self.pair_kernels
            ],
            "lambda_mixes": [
                {"node_id": m.node_id, "term_name": m.term_name,
                 "lambda_name": m.lambda_name, "children": list(m.children)}
                for m in self.lambda_mixes
            ],
            "table_kernels": [
                {"node_id": t.node_id, "term_name": t.term_name,
                 "operator": t.operator, "n_entries": t.n_entries,
                 "params": t.params, "table_digest": t.table_digest,
                 "expression": t.expression,
                 "differentiability": t.differentiability,
                 "assumptions": list(t.assumptions)}
                for t in self.table_kernels
            ],
            "accumulate": ({"node_id": self.accumulate.node_id,
                            "inputs": list(self.accumulate.inputs)}
                           if self.accumulate else None),
        }


def build_mir(system: PhysicalSystem) -> MIRGraph:
    """HIR -> MIR: bind every term through its operator contract, one
    PairKernelNode per (term, endpoint), LambdaMixNode per lambda term."""
    graph = MIRGraph()
    inputs: list[str] = []
    for term in system.terms:
        op = get_operator(term.operator)
        bound = op.bind_term(term, system)
        if bound.indices is not None:  # ADR-005 table operator
            digest = _table_digest(bound)
            graph.table_kernels.append(TableKernelNode(
                node_id=_nid("tk", (term.name, term.operator, digest,
                                    bound.params)),
                term_name=term.name, operator=term.operator,
                n_entries=int(len(bound.indices)), params=dict(bound.params),
                table_digest=digest, expression=op.expression,
                differentiability=op.differentiability,
                assumptions=op.assumptions, bound=bound))
            inputs.append(term.name)
        elif bound.lambda_name is None:
            node = PairKernelNode(
                node_id=_nid("pk", (term.name, bound.pairs, bound.params)),
                term_name=term.name, operator=term.operator,
                pairs=bound.pairs, params=dict(bound.params),
                expression=op.expression,
                differentiability=op.differentiability,
                assumptions=op.assumptions)
            graph.pair_kernels.append(node)
            inputs.append(term.name)
        else:
            ids = {}
            for side, params in (("a", bound.params_a),
                                 ("b", bound.params_b)):
                node = PairKernelNode(
                    node_id=_nid("pk", (term.name, side, bound.pairs,
                                        params)),
                    term_name=f"{term.name}@{side}",
                    operator=term.operator, pairs=bound.pairs,
                    params=dict(params), expression=op.expression,
                    differentiability=op.differentiability,
                    assumptions=op.assumptions)
                graph.pair_kernels.append(node)
                ids[side] = node.node_id
            mix = LambdaMixNode(
                node_id=_nid("mix", (term.name, bound.lambda_name,
                                     ids["a"], ids["b"])),
                term_name=term.name, lambda_name=bound.lambda_name,
                children=(ids["a"], ids["b"]))
            graph.lambda_mixes.append(mix)
            inputs.append(term.name)
    graph.accumulate = AccumulateNode(
        node_id=_nid("acc", tuple(inputs)), inputs=tuple(inputs))
    return graph
