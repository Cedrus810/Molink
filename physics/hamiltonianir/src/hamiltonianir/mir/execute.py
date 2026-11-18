"""MIR execution engine (infrastructure batch).

Executes the MIR graph DIRECTLY from graph-declared data (operator names,
pairs, params, lambda mix children) — no reference to bound HIR terms.
This proves the graph is a COMPLETE executable description of the model:
build_mir(system) -> throw the system away -> execute the graph -> same
numbers.

Honest scope: the numeric kernels are the same single implementation
(numpy_ref.kernels.evaluate_kernel) — this engine verifies graph
completeness and gives MIR a standalone dispatch layer for future
engines (LIR/scheduling), NOT an independent re-derivation of physics
(that role belongs to tests/oracle.py).
"""

from __future__ import annotations

import numpy as np

from hamiltonianir.backends.numpy_ref.kernels import evaluate_kernel
from hamiltonianir.backends.numpy_ref.report import EnergyReport, TermResult
from hamiltonianir.errors import SemanticsError
from hamiltonianir.mir.graph import MIRGraph


def execute_mir(graph: MIRGraph, positions: np.ndarray,
                box: np.ndarray | None, charges_e: np.ndarray,
                lambdas: dict[str, float] | None = None) -> EnergyReport:
    """Evaluate the graph. Positions (N,3) float64 in canonical order;
    lambdas validated for presence only (range checks stay at the
    system/interpreter layer where the LambdaParameter bounds live)."""
    positions = np.asarray(positions, dtype=np.float64)
    lambdas = dict(lambdas) if lambdas else {}

    endpoint_results: dict[str, tuple[float, np.ndarray]] = {}
    for node in graph.pair_kernels:
        energy, forces = evaluate_kernel(node.operator, node.pairs,
                                         node.params, positions, box,
                                         charges_e)
        endpoint_results[node.node_id] = (float(energy),
                                          np.asarray(forces))

    # endpoint kernels are identified by graph structure (children of a
    # LambdaMixNode), never by parsing user-chosen term names
    endpoint_ids = {child for mix in graph.lambda_mixes
                    for child in mix.children}
    term_results: dict[str, TermResult] = {}
    for node in graph.pair_kernels:
        if node.node_id in endpoint_ids:
            continue  # lambda endpoint kernels are consumed via mixes
        term_results[node.term_name] = TermResult(
            node.term_name, node.operator, *endpoint_results[node.node_id])

    for node in graph.table_kernels:  # ADR-005 table operators
        from hamiltonianir.backends.numpy_ref.table_kernels import (
            evaluate_table_term,
        )
        energy, forces = evaluate_table_term(node.bound, positions,
                                             charges_e)
        term_results[node.term_name] = TermResult(
            node.term_name, node.operator, float(energy), np.asarray(forces))

    for mix in graph.lambda_mixes:
        if mix.lambda_name not in lambdas:
            raise SemanticsError(
                f"lambda {mix.lambda_name!r} has no value",
                code="HI-SEM-003")
        t = float(lambdas[mix.lambda_name])
        ua, fa = endpoint_results[mix.children[0]]
        ub, fb = endpoint_results[mix.children[1]]
        term_results[mix.term_name] = TermResult(
            mix.term_name, "lambda_mix", (1.0 - t) * ua + t * ub,
            (1.0 - t) * fa + t * fb, lambda_name=mix.lambda_name,
            dudlambda=ub - ua)

    assert graph.accumulate is not None
    ordered: list[TermResult] = []
    total_energy = 0.0
    total_forces = np.zeros_like(positions)
    for name in graph.accumulate.inputs:
        result = term_results[name]
        ordered.append(result)
        total_energy = total_energy + result.energy
        total_forces = total_forces + result.forces
    return EnergyReport(terms=tuple(ordered), total_energy=total_energy,
                        forces=total_forces, lambdas=lambdas)
