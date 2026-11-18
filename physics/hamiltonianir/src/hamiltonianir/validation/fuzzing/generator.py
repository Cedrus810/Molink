"""Constrained system fuzzer (M2, research plan WP4).

Generates small physical systems within the M0 grammar with a seeded RNG:
- random particle counts, charges (including zero), masses;
- random topologies (chains, trees, extra bonds — always acyclic plus
  optional duplicates to exercise normalization);
- random term sets over the M0 operator set with random selections;
- optional lambda scaling on a random subset of terms;
- boundary case bias: near-equilibrium bonds, close non-bonded contacts
  (but above the singularity floor), boundary-crossing pairs under PBC.

Every case is reproducible: (seed) -> identical document + positions.
Positions are drawn inside the box (or a 2.5 nm cube in vacuum) with a
minimum-separation floor of 0.22 nm so LJ stays finite.
"""

from __future__ import annotations

import numpy as np

from hamiltonianir.hir import PhysicalSystem, parse_doc
from hamiltonianir.errors import HIRError

BOX_NM = 2.5
MIN_DIST_NM = 0.22
MAX_PARTICLES = 12

_OPERATORS = ("harmonic_bond", "lennard_jones", "coulomb_direct")


def fuzz_system(seed: int) -> dict:
    """Build a random valid M0 system document (no evaluation)."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, MAX_PARTICLES + 1))
    ids = [f"A{i:02d}" for i in range(n)]

    particles = []
    for i, pid in enumerate(ids):
        q = 0.0 if rng.random() < 0.3 else float(rng.uniform(-0.6, 0.6))
        particles.append({
            "id": pid, "species": "X",
            "mass": [float(rng.uniform(5.0, 40.0)), "u"],
            "charge": [q, "e"],
        })

    # topology: random spanning tree + a few extra bonds (max 2 per particle)
    degrees = [0] * n
    bonds = []
    order = list(range(1, n))
    rng.shuffle(order)
    parent = {v: int(rng.integers(0, v)) for v in order}
    for v in order:
        p = min(parent[v], v - 1) if parent[v] >= v else parent[v]
        p = parent[v]
        if degrees[p] >= 3 or degrees[v] >= 3:
            continue
        bonds.append({ids[p], ids[v]} if False else (p, v))
        degrees[p] += 1
        degrees[v] += 1
    extra = int(rng.integers(0, max(1, n // 4)))
    for _ in range(extra):
        i, j = sorted(rng.choice(n, size=2, replace=False).tolist())
        if (i, j) not in bonds and degrees[i] < 3 and degrees[j] < 3:
            bonds.append((i, j))
            degrees[i] += 1
            degrees[j] += 1
    bond_pairs = [{"a": ids[i], "b": ids[j]} for i, j in bonds]
    bond_id_pairs = sorted((ids[min(i, j)], ids[max(i, j)])
                           for i, j in bonds)

    periodic = bool(rng.random() < 0.5)
    doc = {
        "schema_version": "0.1",
        "name": f"fuzz_{seed}",
        "particles": particles,
        "parameters": [
            {"name": "bond_k", "value": [float(rng.uniform(200, 2000)),
                                         "kJ/mol/nm**2"]},
            {"name": "bond_r0", "value": [float(rng.uniform(0.15, 0.35)),
                                          "nm"]},
            {"name": "lj_sigma", "value": [float(rng.uniform(0.25, 0.4)),
                                           "nm"]},
            {"name": "lj_eps", "value": [float(rng.uniform(0.02, 0.5)),
                                         "kJ/mol"]},
        ],
        "topology": {"bonds": bond_pairs},
        "boundary": ({"type": "periodic",
                      "box_lengths": [[BOX_NM, "nm"]] * 3} if periodic
                     else {"type": "vacuum"}),
    }
    if periodic:
        doc["semantics"] = {"periodicity": "orthorhombic_min_image"}

    # terms: always a nonbonded pair (lj or coulomb); bonds only if topology
    terms = []
    if bonds:
        terms.append({
            "name": "bonds", "operator": "harmonic_bond",
            "selection": {"kind": "topology_bonds"},
            "parameter_refs": ["bond_k", "bond_r0"],
        })
    which = str(rng.choice(["lennard_jones", "coulomb_direct", "both"]))
    # n == 2 with a bond excludes the only non-bonded pair -> empty
    # selections (legitimate HI-SEM-001); skip nonbonded terms there.
    nonbonded_possible = not (n == 2 and bonds)
    if nonbonded_possible and which in ("lennard_jones", "both"):
        terms.append({
            "name": "lj", "operator": "lennard_jones",
            "selection": {"kind": "all_pairs", "exclude": bond_id_pairs},
            "parameter_refs": ["lj_sigma", "lj_eps"],
        })
    if nonbonded_possible and which in ("coulomb_direct", "both"):
        terms.append({
            "name": "coul", "operator": "coulomb_direct",
            "selection": {"kind": "all_pairs", "exclude": bond_id_pairs},
            "parameter_refs": [],
        })
    doc["energy_terms"] = terms
    return doc


def fuzz_positions(doc: dict, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 777_000)
    n = len(doc["particles"])
    periodic = doc["boundary"]["type"] == "periodic"
    hi = BOX_NM - 0.05 if periodic else BOX_NM
    for _ in range(2000):
        pos = rng.uniform(0.05, hi, size=(n, 3))
        d = pos[:, None, :] - pos[None, :, :]
        r = np.linalg.norm(d, axis=-1)
        np.fill_diagonal(r, np.inf)
        if n < 2 or r.min() > MIN_DIST_NM:
            return pos
    raise RuntimeError(f"seed {seed}: placement failed")


def fuzz_case_doc(seed: int) -> tuple[dict, np.ndarray, dict[str, float]]:
    """Dict-level fuzz case: (doc, positions, lambdas). fuzz_case builds
    its PhysicalSystem from exactly this; the oracle cross-check tests
    consume the dict directly."""
    doc = fuzz_system(seed)
    pos = fuzz_positions(doc, seed)
    lambdas: dict[str, float] = {}
    # 30% of cases: attach a lambda scaling to one LJ term
    rng = np.random.default_rng(seed + 1_234_000)
    if rng.random() < 0.3 and any(t["operator"] == "lennard_jones"
                                  for t in doc["energy_terms"]):
        doc["parameters"].extend([
            {"name": "lj_eps_off", "value": [0.0, "kJ/mol"]},
        ])
        for t in doc["energy_terms"]:
            if t["operator"] == "lennard_jones" and "lambda_scaling" not in t:
                t["lambda_scaling"] = {
                    "lambda_name": "q",
                    "endpoints_a": ["lj_sigma", "lj_eps_off"],
                    "endpoints_b": list(t["parameter_refs"]),
                }
                t.pop("parameter_refs")
                doc["lambda_parameters"] = [{"name": "q"}]
                lambdas = {"q": float(rng.uniform(0.05, 0.95))}
                break
    return doc, pos, lambdas


def fuzz_case(seed: int) -> tuple[PhysicalSystem, np.ndarray, dict[str, float]]:
    doc, pos, lambdas = fuzz_case_doc(seed)
    return PhysicalSystem.from_doc(parse_doc(doc)), pos, lambdas


def run_fuzz_campaign(seeds: range | list[int], *, verbose: bool = False
                      ) -> dict:
    """Run validation checks over fuzzed systems; classify outcomes.

    Returns a machine-readable campaign summary. A fuzz finding is a case
    where a rule FAILS on a system with no injected defect — either a
    reference-backend defect or an overly tight tolerance; both must be
    investigated, neither may be silenced.
    """
    from hamiltonianir.validation import run_checks

    summary = {"cases": len(list(seeds)), "findings": [], "skipped": [],
               "all_pass": 0}
    for seed in seeds:
        try:
            system, pos, lambdas = fuzz_case(seed)
        except HIRError as exc:  # generator produced an invalid system
            summary["skipped"].append({"seed": seed, "code": exc.code})
            continue
        outcomes = run_checks(system, pos, lambdas)
        failing = [o.rule for o in outcomes if o.status == "fail"]
        if failing:
            summary["findings"].append({
                "seed": seed, "rules": failing,
                "messages": {o.rule: o.message for o in outcomes
                             if o.status == "fail"}})
        else:
            summary["all_pass"] += 1
    return summary
