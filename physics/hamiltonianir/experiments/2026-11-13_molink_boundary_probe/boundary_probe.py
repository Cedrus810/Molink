"""MOLINK boundary probe (2026-11-13, exploratory — NOT product code).

Question this probe exercises: where exactly does HamiltonianIR stop
and an execution runtime (MOLINK-shaped) start?

Answer it with running code instead of prose:

  1. ADMIT two plugins against examples/m0_demo.json —
       gaussian_pair_bias        (adds a bias term,  role=reweighting)
       coulomb_minimage_replacement (replaces `coulomb`, role=dynamics)
  2. DIFFERENTIALLY CHECK the replacement against the native term it
     displaces (same physics, independent implementation).
  3. EVALUATE the composed Hamiltonian (numpy reference).
  4. EXPORT `molink_facing_contract.json` — the artifact an execution
     runtime would consume: verified physics facts + composition
     constraints.  Deliberately NO schedule: no ordering, devices,
     streams or placement (design discussion §3, rejected reading #2 —
     HamiltonianIR does not derive scheduling decisions).

Run from anywhere (the script anchors itself to the repo root because
the demo plugin's file-style entry_point resolves relative to the
process working directory):

    PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
    $PY experiments/2026-11-13_molink_boundary_probe/boundary_probe.py

Outputs (this directory):
    molink_facing_contract.json   machine-readable boundary artifact
    probe_stdout.txt is NOT written; summary goes to stdout only.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # …/experiments/<probe>
ROOT = HERE.parents[1]                          # …/HamiltonianIR
sys.path.insert(0, str(ROOT / "src"))

# the demo plugin's entry_point is a repo-relative file path; the plugin
# loader resolves it against the process working directory
os.chdir(ROOT)

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter  # noqa: E402
from hamiltonianir.hir.core import PhysicalSystem  # noqa: E402
from hamiltonianir.hir.schema import PhysicalSystemDoc  # noqa: E402
from hamiltonianir.plugins.admission import admit_plugin, declaration_hash, parse_declaration  # noqa: E402
from hamiltonianir.plugins.evaluation import evaluate_with_plugins  # noqa: E402
from hamiltonianir.serialization.hashing import content_hash  # noqa: E402

# native operator -> physical channel (same vocabulary as the plugin
# declaration's energy_channel, so the runtime sees ONE inventory)
NATIVE_CHANNEL = {
    "harmonic_bond": "bonded",
    "lennard_jones": "dispersion",
    "coulomb_direct": "electrostatics",
}

LAMBDA_VALUES = {"q": 0.5}          # m0_demo's lambda parameter is `q`
BIAS_PARAMS = {"k": (10.0, "kJ/mol"), "r0": (0.25, "nm"),
               "w": (0.05, "nm")}   # handoff 2026-11-10 §0 values


def load_demo() -> tuple[PhysicalSystemDoc, np.ndarray, tuple[float, float, float] | None]:
    doc = PhysicalSystemDoc.model_validate(
        json.loads((ROOT / "examples/m0_demo.json").read_text(encoding="utf-8")))
    positions = np.asarray(
        json.loads((ROOT / "examples/m0_demo_positions.json")
                   .read_text(encoding="utf-8")), dtype=np.float64)
    box = None
    if doc.boundary.type == "periodic":
        box = tuple(float(v) for v, _ in doc.boundary.box_lengths)
    return doc, positions, box


def replacement_declaration() -> dict:
    return {
        "schema_version": "0.1",
        "name": "coulomb_minimage_replacement",
        "kind": "energy_term",
        "entry_point": f"{HERE / 'plugins_src/coulomb_minimage_replacement.py'}"
                       ":coulomb_minimage_replacement",
        "selection_atoms": (),
        "param_contract": [
            {"name": "q1", "unit": "e", "description": "charge H1"},
            {"name": "q2", "unit": "e", "description": "charge H2"},
            {"name": "q3", "unit": "e", "description": "charge O"},
            {"name": "q4", "unit": "e", "description": "charge W"},
        ],
        "provides_forces": True,
        "differentiability": "analytic",
        "role_in_hamiltonian": "dynamics",
        "energy_channel": "electrostatics",
        "displaces_terms": ("coulomb",),
    }


def m0_charges(doc: PhysicalSystemDoc) -> dict[str, tuple[float, str]]:
    """Charges keyed by the DECLARATION's contract names (q1..qN, in
    canonical particle order), not by particle id."""
    return {f"q{i}": (float(p.charge[0]), "e")
            for i, p in enumerate(doc.particles, start=1)}


def native_term_entry(doc: PhysicalSystemDoc, term) -> dict:
    lam = term.lambda_scaling
    return {
        "term": term.name,
        "source": "native",
        "operator": term.operator,
        "energy_channel": NATIVE_CHANNEL[term.operator],
        "selection_kind": term.selection.kind,
        "provides_forces": True,          # all M0 operators are analytic
        "differentiability": "analytic",  # D4: analytic gradients + FD cross-check
        "role_in_hamiltonian": "dynamics",
        "provides_dudlambda": "native_linear_interpolation" if lam else False,
        "lambda_coupling": lam.model_dump(mode="json") if lam else None,
        "parameter_refs": list(term.parameter_refs or ()),
    }


def plugin_term_entry(decl, admission) -> dict:
    return {
        "term": decl.name,
        "source": "plugin",
        "energy_channel": decl.energy_channel,
        "selection_atoms": list(decl.selection_atoms),
        "provides_forces": decl.provides_forces,
        "differentiability": decl.differentiability,
        "role_in_hamiltonian": decl.role_in_hamiltonian,
        "provides_dudlambda": decl.provides_dudlambda,
        "has_external_state": decl.has_external_state,
        "lambda_namespace": list(decl.lambda_namespace),
        "param_contract": [
            {"name": p.name, "unit": p.unit, "description": p.description}
            for p in decl.param_contract
        ],
        "displaces_terms": list(decl.displaces_terms),
        "admission_anchor": {
            "verdict": admission.verdict,
            "stage_reached": admission.stage_reached,
            "declaration_hash": admission.declaration_hash,
            "system_hash": admission.system_hash,
            "tolerance_policy_id": admission.tolerance_policy_id,
            "measured": admission.measured,
        },
    }


def main() -> None:
    doc, positions, box = load_demo()
    n = len(doc.particles)

    # ---- 1. admission (physics layer: declare -> check -> oracle) ----
    bias_decl = parse_declaration(json.loads(
        (ROOT / "examples/plugins/gaussian_pair_bias.declaration.json")
        .read_text(encoding="utf-8")))
    bias_adm = admit_plugin(bias_decl, doc, positions, BIAS_PARAMS, box=box)
    assert bias_adm.verdict == "admitted", bias_adm.to_json()

    es_decl = parse_declaration(replacement_declaration())
    es_params = m0_charges(doc)
    es_adm = admit_plugin(es_decl, doc, positions, es_params, box=box)
    assert es_adm.verdict == "admitted", es_adm.to_json()

    # ---- 2. differential check: replacement vs the term it displaces --
    full = NumPyReferenceInterpreter(PhysicalSystem.from_doc(doc)) \
        .evaluate(positions, LAMBDA_VALUES)
    native_coulomb = full.term("coulomb").energy

    # ---- 3. composed evaluation (displacement applied) ----------------
    merged = evaluate_with_plugins(
        doc, positions,
        [(bias_decl, bias_adm, BIAS_PARAMS),
         (es_decl, es_adm, es_params)],
        lambdas=LAMBDA_VALUES)
    es_energy = merged.report.term("coulomb_minimage_replacement").energy
    bias_energy = merged.report.term("gaussian_pair_bias").energy
    parity_delta = abs(es_energy - native_coulomb)

    # totals consistency: native-minus-displaced + plugins (reweighting
    # role included; observable role would be excluded — none here)
    expected_total = (full.total_energy - native_coulomb) + es_energy + bias_energy
    total_delta = abs(merged.report.total_energy - expected_total)

    assert merged.displaced_terms == ("coulomb",), merged.displaced_terms
    assert parity_delta < 1e-9, f"replacement parity broken: {parity_delta}"
    assert total_delta < 1e-9, f"totals inconsistent: {total_delta}"

    # ---- 4. the boundary artifact -------------------------------------
    terms = [native_term_entry(doc, t) for t in doc.energy_terms]
    terms.append(plugin_term_entry(es_decl, es_adm))
    terms.append(plugin_term_entry(bias_decl, bias_adm))

    contract = {
        "contract_version": "0.1-probe",
        "producer": "experiments/2026-11-13_molink_boundary_probe/boundary_probe.py",
        "boundary_protocol": {
            "what_this_artifact_is":
                "verified physics facts and composition constraints for "
                "an execution runtime (MOLINK-shaped)",
            "what_this_artifact_is_not":
                "a schedule: no ordering, device, stream, memory or "
                "placement decisions are emitted — the runtime owns the "
                "final schedule (molink ARCH §4.1); emitting one would "
                "repeat the reading the user rejected (design discussion "
                "§3 #2)",
            "hamiltonian_ir_settles": [
                "term inventory with physical channels (one inventory for "
                "native and plugin terms)",
                "displacement: which terms no longer exist in the workload",
                "per-term role as DECLARED (dynamics/reweighting/observable), "
                "enforced at evaluation, not advisory",
                "electrostatics computed exactly once (admission audit)",
                "canonical units; callables only ever see canonical float64",
                "per-plugin F=-grad U verified by oracle (5-point FD, "
                "tolerance policy + measured residuals attached)",
                "bitwise determinism and PBC minimum-image invariance",
                "fixed accumulation order (native declaration order, then "
                "plugins by name)",
                "content hashes: system and each plugin declaration, so any "
                "later stage can re-verify it holds the same workload",
            ],
            "runtime_decides": [
                "execution ordering and dependency edges at runtime level",
                "device, stream and memory-residency placement",
                "fusion / implementation version selection / codegen",
                "evaluation frequency and placement of reporting-only terms",
                "stepping/integration — owned by NOBODY in the current "
                "stack (HamiltonianIR has no integrator; honest gap, "
                "CONSTRUCTION_PLAN §8 known limitations)",
            ],
        },
        "system": {
            "name": doc.name,
            "schema_version": doc.schema_version,
            "content_hash": content_hash(doc),
            "n_particles": n,
            "particle_ids": [p.id for p in doc.particles],
            "boundary": {"type": doc.boundary.type,
                         "box_lengths_nm": list(box) if box else None},
            "lambda_parameters": [lp.name for lp in doc.lambda_parameters],
            "lambda_values_used": dict(LAMBDA_VALUES),
        },
        "terms": terms,
        "composition": {
            "displaced_terms": list(merged.displaced_terms),
            "observable_only_terms": list(merged.observable_terms),
            "reweighting_terms": ["gaussian_pair_bias"],
            "dynamics_terms": ["bonds", "lj", "coulomb_minimage_replacement"],
            "accumulation_order": [t.name for t in merged.report.terms],
            "note_roles_semantics": "observable terms are reported but "
                                    "excluded from total energy/forces; "
                                    "reweighting terms enter totals in the "
                                    "current P2 semantics (semantics.md §7a)",
        },
        "constraints_for_the_runtime": [
            {"constraint": "must_not_be_scheduled", "term": "coulomb",
             "reason": "displaced by admitted plugin "
                       "coulomb_minimage_replacement; the term no longer "
                       "exists in this workload"},
            {"constraint": "at_most_one_claimant", "channel": "electrostatics",
             "current_claimant": "coulomb_minimage_replacement",
             "reason": "admission audit guarantees single counting; adding "
                       "another electrostatics claimant requires re-admission "
                       "of the whole composition"},
            {"constraint": "reporting_only", "term": "gaussian_pair_bias",
             "reason": None},
        ],
        "verification_anchors": {
            "plugins": [
                plugin_term_entry(d, a)["admission_anchor"]
                for d, a in ((es_decl, es_adm), (bias_decl, bias_adm))
            ],
            "replacement_differential_check": {
                "native_term": "coulomb",
                "plugin": "coulomb_minimage_replacement",
                "native_energy_kj_mol": native_coulomb,
                "plugin_energy_kj_mol": es_energy,
                "abs_delta": parity_delta,
            },
            "totals_check": {
                "expected_total_kj_mol": expected_total,
                "merged_total_kj_mol": merged.report.total_energy,
                "abs_delta": total_delta,
            },
        },
    }

    out = HERE / "molink_facing_contract.json"
    out.write_text(json.dumps(contract, indent=2, sort_keys=True,
                              ensure_ascii=False) + "\n",
                   encoding="utf-8")

    # ---- 5. human summary ---------------------------------------------
    print("boundary probe OK")
    print(f"  system            : {doc.name}  ({n} particles, "
          f"{doc.boundary.type})")
    print(f"  plugins admitted  : {bias_decl.name} (reweighting, adds), "
          f"{es_decl.name} (dynamics, displaces 'coulomb')")
    print(f"  replacement parity: |dE| = {parity_delta:.3e} "
          f"(native {native_coulomb:.10f} vs plugin {es_energy:.10f})")
    print(f"  merged total      : {merged.report.total_energy:.10f} "
          f"kJ/mol  (consistency delta {total_delta:.3e})")
    print(f"  accumulation order: "
          f"{' -> '.join(t.name for t in merged.report.terms)}")
    print(f"  contract written  : {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
