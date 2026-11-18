"""Independent physics oracle for the shared test generator.

Deliberately independent of the hamiltonianir package: NO imports from
src/. It walks the raw document dict by name (the generator's documented
shape), does scalar double-loops, its own min-image, and its own finite
differences. It anchors tests/helpers.py against same-source-same-error
risk: the fuzzer, random parity cases and defect cases all share that
generator, so an oracle check on its output breaks the symmetry.

The only shared number is the Coulomb constant — a physical constant
(138.93545764438198 kJ nm / mol / e^2, CODATA-2018 = OpenMM 8.5.2), not
implementation code.
"""

from __future__ import annotations

import math

import numpy as np

KE = 138.93545764438198  # kJ nm / (mol e^2), CODATA-2018


def _min_image_component(delta: float, box_len: float) -> float:
    if box_len <= 0.0:
        return delta
    return delta - round(delta / box_len) * box_len


def _pair_distance(r1, r2, box) -> float:
    total = 0.0
    for c in range(3):
        d = r2[c] - r1[c]
        if box is not None:
            d = _min_image_component(d, box[c])
        total += d * d
    return math.sqrt(total)


def _param_values(doc: dict) -> dict:
    return {p["name"]: p["value"][0] for p in doc.get("parameters", [])}


def _term_pairs(doc: dict, term: dict, ids: list[str]) -> list[tuple[int, int]]:
    index = {pid: i for i, pid in enumerate(ids)}
    sel = term["selection"]
    if sel["kind"] == "topology_bonds":
        return sorted((min(index[b["a"]], index[b["b"]]),
                       max(index[b["a"]], index[b["b"]]))
                      for b in doc.get("topology", {}).get("bonds", []))
    if sel["kind"] == "pair_list":
        return sorted((min(index[a], index[b]), max(index[a], index[b]))
                      for a, b in sel.get("pairs", []))
    excluded = {(min(index[a], index[b]), max(index[a], index[b]))
                for a, b in sel.get("exclude", [])}
    n = len(ids)
    return sorted((i, j) for i in range(n) for j in range(i + 1, n)
                  if (i, j) not in excluded)


def _term_energy(op: str, values: list[float], pairs, positions, box,
                 charges: dict, ids: list[str]) -> float:
    """Scalar pair-sum energy of one term; `values` follow the operator's
    parameter order (harmonic: k, r0; LJ: sigma, epsilon; Coulomb: none)."""
    total = 0.0
    if op == "harmonic_bond":
        k, r0 = values
        for i, j in pairs:
            r = _pair_distance(positions[i], positions[j], box)
            total += k * (r - r0) ** 2
    elif op == "lennard_jones":
        sigma, eps = values
        for i, j in pairs:
            r = _pair_distance(positions[i], positions[j], box)
            sr6 = (sigma / r) ** 6
            total += 4.0 * eps * (sr6 * sr6 - sr6)
    elif op == "coulomb_direct":
        for i, j in pairs:
            r = _pair_distance(positions[i], positions[j], box)
            total += KE * charges[ids[i]] * charges[ids[j]] / r
    else:
        raise ValueError(f"oracle does not know operator {op!r}")
    return total


def oracle_energy(doc: dict, positions,
                  lambdas: dict[str, float] | None = None) -> float:
    """Total scalar energy of a generated-system document.

    Lambda terms follow the declared semantics literally: evaluate the
    term at endpoint A and at endpoint B, then mix the ENERGIES,
    U = (1-t) U_A + t U_B. (Mixing parameters instead is only exact when
    U is linear in every changed parameter.)
    """
    params = _param_values(doc)
    box = None
    if doc["boundary"]["type"] == "periodic":
        box = [bl[0] for bl in doc["boundary"]["box_lengths"]]

    ids = [p["id"] for p in doc["particles"]]
    charges = {p["id"]: p["charge"][0] for p in doc["particles"]}

    total = 0.0
    for term in doc.get("energy_terms", []):
        pairs = _term_pairs(doc, term, ids)
        op = term["operator"]
        ls = term.get("lambda_scaling")
        if ls is None:
            values = [params[n] for n in term.get("parameter_refs", [])]
            total += _term_energy(op, values, pairs, positions, box,
                                  charges, ids)
            continue
        value = (lambdas or {}).get(ls["lambda_name"])
        if value is None:
            raise KeyError(f"lambda {ls['lambda_name']!r} not provided")
        ua = _term_energy(op, [params[n] for n in ls["endpoints_a"]],
                          pairs, positions, box, charges, ids)
        ub = _term_energy(op, [params[n] for n in ls["endpoints_b"]],
                          pairs, positions, box, charges, ids)
        total += (1.0 - value) * ua + value * ub
    return total


def oracle_forces_fd(doc: dict, positions,
                     lambdas: dict[str, float] | None = None,
                     min_scale: float = 0.1) -> np.ndarray:
    """Forces = -grad U from 5-point central differences of the oracle
    energy — an independent force reference for the analytic kernels."""
    positions = np.asarray(positions, dtype=np.float64)
    grad = np.zeros_like(positions)
    cbrt_eps = float(np.finfo(np.float64).eps ** (1.0 / 3.0))
    for i in range(positions.shape[0]):
        for k in range(positions.shape[1]):
            q = positions[i, k]
            h = cbrt_eps * max(abs(q), min_scale)
            vals = []
            for sign, mult in ((+1, 1), (+1, 2), (-1, 1), (-1, 2)):
                pert = positions.copy()
                pert[i, k] = q + sign * mult * h
                vals.append(oracle_energy(doc, pert, lambdas))
            f1, f2, f_1, f_2 = vals
            grad[i, k] = (-f2 + 8.0 * f1 - 8.0 * f_1 + f_2) / (12.0 * h)
    return -grad
