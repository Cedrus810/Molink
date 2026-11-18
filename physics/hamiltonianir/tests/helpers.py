"""Shared builders for randomized small test systems.

Deterministic given (n, seed): used by property tests, defect injection and
the evidence generator. All systems keep minimum pairwise separation above
~0.25 nm so LJ stays finite; bonded pairs are excluded from non-bonded
terms (explicit 1-2 exclusions, the only exclusion rule M0 supports).
"""

from __future__ import annotations

import numpy as np

BOX_NM = 2.5


def random_positions(n: int, seed: int, box: float = BOX_NM,
                     min_dist: float = 0.25) -> np.ndarray:
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        pos = rng.uniform(0.05, box - 0.05, size=(n, 3))
        d = pos[:, None, :] - pos[None, :, :]
        r = np.linalg.norm(d, axis=-1)
        np.fill_diagonal(r, np.inf)
        if n < 2 or r.min() > min_dist:
            return pos
    raise RuntimeError("could not place particles with min distance")


def random_system_doc(n: int, seed: int, periodic: bool = False,
                      with_lambda: bool = False) -> dict:
    ids = [f"P{i:02d}" for i in range(n)]
    chain = list(zip(ids[:-1], ids[1:]))
    # 1-2 exclusions keep LJ finite on bonded pairs; for n == 2 the only
    # pair IS the bond, and excluding it would empty the non-bonded
    # selections (a legitimate HI-SEM-001), so we keep it included there.
    exclusions = [[a, b] for a, b in chain] if n > 2 else []
    charges = [((-1.0) ** i) * 0.3 for i in range(n)]

    particles = [
        {"id": pid, "species": "X", "mass": [10.0 + i, "u"],
         "charge": [charges[i], "e"]}
        for i, pid in enumerate(ids)
    ]
    parameters = [
        {"name": "bond_k", "value": [800.0, "kJ/mol/nm**2"]},
        {"name": "bond_r0", "value": [0.25, "nm"]},
        {"name": "lj_s", "value": [0.3, "nm"]},
        {"name": "lj_e_on", "value": [0.1, "kJ/mol"]},
        {"name": "lj_e_off", "value": [0.0, "kJ/mol"]},
    ]
    if with_lambda:
        lj_term = {"name": "lj", "operator": "lennard_jones",
                   "selection": {"kind": "all_pairs", "exclude": exclusions},
                   "lambda_scaling": {"lambda_name": "q",
                                      "endpoints_a": ["lj_s", "lj_e_off"],
                                      "endpoints_b": ["lj_s", "lj_e_on"]}}
    else:
        lj_term = {"name": "lj", "operator": "lennard_jones",
                   "selection": {"kind": "all_pairs", "exclude": exclusions},
                   "parameter_refs": ["lj_s", "lj_e_on"]}
    terms = [
        {"name": "bonds", "operator": "harmonic_bond",
         "selection": {"kind": "topology_bonds"},
         "parameter_refs": ["bond_k", "bond_r0"]},
        lj_term,
        {"name": "coul", "operator": "coulomb_direct",
         "selection": {"kind": "all_pairs", "exclude": exclusions},
         "parameter_refs": []},
    ]
    doc = {
        "schema_version": "0.1",
        "name": f"random_{n}_{seed}{'_p' if periodic else ''}"
                f"{'_l' if with_lambda else ''}",
        "particles": particles,
        "parameters": parameters,
        "topology": {"bonds": [{"a": a, "b": b} for a, b in chain]} if chain
        else {},
        "energy_terms": terms,
        "lambda_parameters": ([{"name": "q"}] if with_lambda else []),
    }
    if periodic:
        doc["boundary"] = {"type": "periodic",
                           "box_lengths": [[BOX_NM, "nm"]] * 3}
        doc["semantics"] = {"periodicity": "orthorhombic_min_image"}
    else:
        doc["boundary"] = {"type": "vacuum"}
        doc["semantics"] = {"periodicity": "vacuum"}
    return doc


def build_case(n: int, seed: int, periodic: bool = False,
               with_lambda: bool = False):
    """(doc_dict, positions, lambdas) ready for the interpreter."""
    doc = random_system_doc(n, seed, periodic, with_lambda)
    positions = random_positions(n, 10_000 + seed)
    lambdas = {"q": 0.3} if with_lambda else {}
    return doc, positions, lambdas
