"""ADR-005 calibration: imported-model (NumPy reference) vs OpenMM
Reference (float64), per force, plus 5-point FD force checks.

Quantities (same metrics as tolerance_policies/m1_parity_v1.json):
  energy: |E_ref - E_ours| / max(|E_ref|, 1 kJ/mol)
  force:  max |F_ref - F_ours| / max(max |F_ref|, 1 kJ/mol/nm)
  FD:     scaled_residual(F_ours, -grad_FD U_ours), derivatives.finitediff

Writes results.json next to this script. Run from the repository root:
  PYTHONPATH=src:. $PY experiments/2026-11-16_adr005_import/measure_parity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter  # noqa: E402
from hamiltonianir.derivatives import fd_gradient, scaled_residual  # noqa: E402
from hamiltonianir.hir import PhysicalSystem, parse_doc  # noqa: E402
from hamiltonianir.importers.openmm_system import (  # noqa: E402
    from_openmm,
    import_openmm_system,
)
from tests.openmm_synthetic import (  # noqa: E402
    TERM_FOR_FORCE,
    openmm_reference_terms,
    synthetic_system,
)

S4 = ROOT / "tests/corpus/external/jaxpbsa_s4"
OUT = Path(__file__).resolve().parent / "results.json"


def metrics(ref, ours):
    e_ref, f_ref = ref
    e, f = ours
    return (abs(e_ref - e) / max(abs(e_ref), 1.0),
            float(np.max(np.abs(f_ref - f)) / max(np.max(np.abs(f_ref)), 1.0)))


def compare(system_omm, itp, pos, label, rows):
    ref = openmm_reference_terms(system_omm, pos)
    rep = itp.evaluate(pos)
    for force, term in TERM_FOR_FORCE.items():
        if force not in ref:
            continue
        t = rep.term(term)
        e, f = metrics(ref[force], (t.energy, t.forces))
        rows.append({"case": label, "force": force, "energy": e, "force_res": f})


def main() -> int:
    import openmm
    rows, fd_rows = [], []

    # S4: canonical geometry + 4 perturbed (Gaussian, sigma 0.005 nm)
    doc, pos0, _ = import_openmm_system(S4 / "S4_system.xml",
                                        S4 / "S4_complex.cif")
    s4_omm = openmm.XmlSerializer.deserialize((S4 / "S4_system.xml").read_text())
    s4_itp = NumPyReferenceInterpreter(PhysicalSystem.from_doc(parse_doc(doc)))
    rng = np.random.default_rng(20261116)
    for g in range(5):
        pos = pos0 if g == 0 else pos0 + rng.normal(scale=0.005,
                                                    size=pos0.shape)
        compare(s4_omm, s4_itp, pos, f"S4_geom{g}", rows)
    # S4 FD on bonded terms (nonbonded is 2.7 s per evaluation; FD on it
    # is covered by the synthetic systems), 12 random atoms
    atoms = rng.choice(len(pos0), size=12, replace=False)
    rep0 = s4_itp.evaluate(pos0)
    for term in ("bonds_1", "angles_1", "torsions_1"):
        bound = next(b for b in s4_itp._terms if b.term_name == term)
        from hamiltonianir.backends.numpy_ref.kernels import evaluate_bound_term
        sub = pos0[atoms]

        def energy(p, bound=bound):
            full = pos0.copy()
            full[atoms] = p
            return evaluate_bound_term(bound, full, None,
                                       s4_itp._charges)[0]
        grad = fd_gradient(sub, energy)
        fd_rows.append({"case": "S4_subset12", "term": term,
                        "fd_residual": scaled_residual(
                            -rep0.term(term).forces[atoms], grad)})

    # synthetic systems with random torsion phases
    for seed in range(10):
        system, top, pos = synthetic_system(8 + seed % 5, seed)
        d, pos, _ = from_openmm(system, top, pos, name=f"syn{seed}")
        itp = NumPyReferenceInterpreter(PhysicalSystem.from_doc(parse_doc(d)))
        compare(system, itp, pos, f"synthetic_{seed}", rows)
        rep = itp.evaluate(pos)
        for term in TERM_FOR_FORCE.values():
            grad = fd_gradient(pos, lambda p, t=term:
                               itp.evaluate(p).term(t).energy)
            fd_rows.append({"case": f"synthetic_{seed}", "term": term,
                            "fd_residual": scaled_residual(
                                -rep.term(term).forces, grad)})

    summary = {
        "max_energy_residual": max(r["energy"] for r in rows),
        "max_force_residual": max(r["force_res"] for r in rows),
        "max_fd_residual": max(r["fd_residual"] for r in fd_rows),
        "n_parity_rows": len(rows), "n_fd_rows": len(fd_rows),
        "openmm_version": openmm.__version__,
    }
    OUT.write_text(json.dumps({"summary": summary, "parity": rows,
                               "fd": fd_rows}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    worst = sorted(rows, key=lambda r: -max(r["energy"], r["force_res"]))[:4]
    for r in worst:
        print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
