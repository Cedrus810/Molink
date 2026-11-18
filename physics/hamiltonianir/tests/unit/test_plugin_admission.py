"""Plugin admission closed loop (chassis P1, ADR-004).

Covers: the demo plugin admitted end-to-end (vacuum + PBC), every static
rejection code, every oracle rejection mode (determinism, finiteness,
F=-grad U, translation invariance, minimum-image invariance, callable
contract), and report reproducibility. All seeds and probe constants are
fixed; reports must be byte-identical across reruns.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hamiltonianir.errors import PluginAdmissionError
from hamiltonianir.hir.schema import (
    BoundaryDoc,
    EnergyTermDoc,
    ParameterDoc,
    ParticleDoc,
    PhysicalSystemDoc,
    SelectionDoc,
    SemanticsDoc,
)
from hamiltonianir.plugins import admit_plugin, parse_declaration

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_PLUGIN = REPO_ROOT / "examples" / "plugins" / "gaussian_pair_bias.py"
DEMO_DECLARATION = (REPO_ROOT / "examples" / "plugins" /
                    "gaussian_pair_bias.declaration.json")

DEMO_PARAMS = {"k": (10.0, "kJ/mol"), "r0": (0.25, "nm"), "w": (0.05, "nm")}


def demo_decl(**overrides) -> dict:
    decl = {
        "schema_version": "0.1",
        "name": "gaussian_pair_bias",
        "kind": "energy_term",
        "entry_point": f"{DEMO_PLUGIN}:gaussian_pair_bias",
        "selection_atoms": ["H1", "H2"],
        "param_contract": [
            {"name": "k", "unit": "kJ/mol"},
            {"name": "r0", "unit": "nm"},
            {"name": "w", "unit": "nm"},
        ],
        "provides_forces": True,
        "differentiability": "analytic",
        "role_in_hamiltonian": "reweighting",
        "energy_channel": "bias",
    }
    decl.update(overrides)
    return decl


def two_particle_system(*, periodic=False, extra_term_names=()) -> PhysicalSystemDoc:
    particles = (
        ParticleDoc(id="H1", species="H", mass=(1.008, "u"), charge=(0.0, "e")),
        ParticleDoc(id="H2", species="H", mass=(1.008, "u"), charge=(0.0, "e")),
    )
    terms = []
    for i, name in enumerate(extra_term_names):
        terms.append(EnergyTermDoc(
            name=name, operator="harmonic_bond",
            selection=SelectionDoc(kind="atom_list", atoms=("H1", "H2")),
            parameter_refs=()))
    return PhysicalSystemDoc(
        schema_version="0.1", name="admission_test",
        particles=particles,
        boundary=BoundaryDoc(type="periodic",
                             box_lengths=((2.0, "nm"),) * 3) if periodic
        else BoundaryDoc(type="vacuum"),
        energy_terms=tuple(terms),
        semantics=SemanticsDoc(periodicity="orthorhombic_min_image")
        if periodic else SemanticsDoc(),
    )


def coulomb_system(coulomb_term_names=("coul",)) -> PhysicalSystemDoc:
    particles = tuple(
        ParticleDoc(id=f"P{i}", species="C", mass=(12.011, "u"),
                    charge=(q, "e"))
        for i, q in enumerate((0.4, -0.2, 0.3, -0.1), start=1)
    )
    terms = tuple(
        EnergyTermDoc(name=name, operator="coulomb_direct",
                      selection=SelectionDoc(kind="all_pairs"),
                      parameter_refs=())
        for name in coulomb_term_names
    )
    return PhysicalSystemDoc(
        schema_version="0.1", name="coulomb_admission_test",
        particles=particles,
        boundary=BoundaryDoc(type="vacuum"),
        energy_terms=terms,
    )


VACUUM_POSITIONS = np.array([[0.1, 0.1, 0.1],
                             [0.3, 0.1, 0.1]])

COULOMB_POSITIONS = np.array([[0.2, 0.2, 0.2],
                              [0.5, 0.2, 0.2],
                              [0.2, 0.6, 0.2],
                              [0.6, 0.6, 0.5]])


def rejected_codes(report) -> tuple[str, ...]:
    return report.rejected_codes


def write_plugin(tmp_path: Path, body: str, fname: str, attr: str) -> dict:
    path = tmp_path / fname
    path.write_text(body)
    return {"entry_point": f"{path}:{attr}"}


# ---------------------------------------------------------------- admitted


def test_demo_plugin_admitted_vacuum():
    report = admit_plugin(parse_declaration(demo_decl()),
                          two_particle_system(), VACUUM_POSITIONS,
                          DEMO_PARAMS)
    assert report.verdict == "admitted"
    assert report.stage_reached == "oracle"
    assert all(f.status in ("pass", "not_applicable")
               for f in report.findings)
    measured = report.measured
    assert measured["max_scaled_force_residual"] < 1e-6
    assert measured["translation_relative_shift"] <= 1e-10


def test_demo_plugin_admitted_pbc_min_image():
    report = admit_plugin(parse_declaration(demo_decl()),
                          two_particle_system(periodic=True),
                          VACUUM_POSITIONS, DEMO_PARAMS,
                          box=(2.0, 2.0, 2.0))
    assert report.verdict == "admitted"
    statuses = {f.check: f.status for f in report.findings}
    assert statuses["minimum_image_invariance"] == "pass"


def test_example_declaration_json_admitted():
    raw = json.loads(DEMO_DECLARATION.read_text())
    # make the file-relative entry point absolute for this process' cwd
    raw["entry_point"] = f"{DEMO_PLUGIN}:gaussian_pair_bias"
    report = admit_plugin(parse_declaration(raw),
                          two_particle_system(), VACUUM_POSITIONS,
                          DEMO_PARAMS)
    assert report.verdict == "admitted"


def test_energy_only_plugin_admitted():
    decl = demo_decl(name="gaussian_bias_energy_only",
                     provides_forces=False, differentiability="none",
                     role_in_hamiltonian="observable")
    report = admit_plugin(parse_declaration(decl),
                          two_particle_system(), VACUUM_POSITIONS,
                          DEMO_PARAMS)
    assert report.verdict == "admitted"
    statuses = {f.check: f.status for f in report.findings}
    assert statuses["force_gradient_consistency"] == "not_applicable"


def test_selection_slicing_admitted():
    """The harness passes ONLY the declared selection's rows: the demo
    pair plugin must admit on a 3-particle system when the selection
    names 2 of them."""
    particles = (
        ParticleDoc(id="H1", species="H", mass=(1.008, "u"), charge=(0.0, "e")),
        ParticleDoc(id="H2", species="H", mass=(1.008, "u"), charge=(0.0, "e")),
        ParticleDoc(id="O1", species="O", mass=(15.999, "u"), charge=(0.0, "e")),
    )
    system = PhysicalSystemDoc(
        schema_version="0.1", name="slicing_test",
        particles=particles, boundary=BoundaryDoc(type="vacuum"),
    )
    positions = np.array([[0.1, 0.1, 0.1],
                          [0.3, 0.1, 0.1],
                          [0.5, 0.3, 0.2]])
    report = admit_plugin(parse_declaration(demo_decl()), system,
                          positions, DEMO_PARAMS)
    assert report.verdict == "admitted"


def test_electrostatics_replacement_admitted(tmp_path):
    """A declared electrostatics plugin that displaces the system's
    coulomb term passes the single-count audit AND the oracle."""
    body = """
import numpy as np

KE = 138.93545764438198

def electrostatics_replacement(positions, box, params, lambdas):
    q = np.asarray(positions, dtype=np.float64)
    n = q.shape[0]
    charges = np.array([float(params[f"q{i}"]) for i in range(n)])
    energy = 0.0
    forces = np.zeros_like(q)
    for i in range(n):
        for j in range(i + 1, n):
            d = q[j] - q[i]
            r = float(np.linalg.norm(d))
            if r == 0.0:
                raise ValueError("coincident particles")
            energy += KE * charges[i] * charges[j] / r
            fij = KE * charges[i] * charges[j] * d / r ** 3
            forces[j] += fij
            forces[i] -= fij
    return energy, forces
"""
    entry = write_plugin(tmp_path, body, "es_replacement.py",
                         "electrostatics_replacement")
    decl = {
        "schema_version": "0.1",
        "name": "electrostatics_replacement",
        "kind": "energy_term",
        "entry_point": entry["entry_point"],
        "param_contract": [
            {"name": f"q{i}", "unit": "e"} for i in range(4)
        ],
        "provides_forces": True,
        "differentiability": "analytic",
        "role_in_hamiltonian": "dynamics",
        "energy_channel": "electrostatics",
        "displaces_terms": ("coul",),
    }
    params = {f"q{i}": (q, "e")
              for i, q in enumerate((0.4, -0.2, 0.3, -0.1))}
    positions = np.array([[0.2, 0.2, 0.2],
                          [0.5, 0.2, 0.2],
                          [0.2, 0.6, 0.2],
                          [0.6, 0.6, 0.5]])
    report = admit_plugin(parse_declaration(decl), coulomb_system(),
                          positions, params)
    assert report.verdict == "admitted", report.to_json()


# ------------------------------------------------- static-stage rejections


def test_reject_unknown_particle():
    decl = demo_decl(selection_atoms=["H1", "X9"])
    report = admit_plugin(parse_declaration(decl),
                          two_particle_system(), VACUUM_POSITIONS,
                          DEMO_PARAMS)
    assert report.verdict == "rejected"
    assert "HI-REF-003" in rejected_codes(report)


def test_reject_name_collision():
    decl = demo_decl(name="bond")
    system = two_particle_system(extra_term_names=("bond",))
    report = admit_plugin(parse_declaration(decl), system,
                          VACUUM_POSITIONS, DEMO_PARAMS)
    assert report.verdict == "rejected"
    assert "HI-REF-006" in rejected_codes(report)


def test_reject_unknown_lambda():
    decl = demo_decl(lambda_namespace=["lambda_sterics"])
    report = admit_plugin(parse_declaration(decl),
                          two_particle_system(), VACUUM_POSITIONS,
                          DEMO_PARAMS)
    assert report.verdict == "rejected"
    assert "HI-PLG-002" in rejected_codes(report)


def test_reject_electrostatics_double_count():
    decl = {
        "schema_version": "0.1",
        "name": "electrostatics_replacement",
        "kind": "energy_term",
        "entry_point": f"{DEMO_PLUGIN}:gaussian_pair_bias",
        "param_contract": [{"name": "k", "unit": "kJ/mol"}],
        "provides_forces": False,
        "differentiability": "none",
        "role_in_hamiltonian": "dynamics",
        "energy_channel": "electrostatics",
    }
    report = admit_plugin(parse_declaration(decl), coulomb_system(),
                          COULOMB_POSITIONS, {"k": (1.0, "kJ/mol")})
    assert report.verdict == "rejected"
    assert "HI-PLG-003" in rejected_codes(report)


def test_reject_partial_electrostatics_displacement():
    decl = {
        "schema_version": "0.1",
        "name": "electrostatics_replacement",
        "kind": "energy_term",
        "entry_point": f"{DEMO_PLUGIN}:gaussian_pair_bias",
        "param_contract": [{"name": "k", "unit": "kJ/mol"}],
        "provides_forces": False,
        "differentiability": "none",
        "role_in_hamiltonian": "dynamics",
        "energy_channel": "electrostatics",
        "displaces_terms": ("coul_a",),
    }
    report = admit_plugin(parse_declaration(decl),
                          coulomb_system(coulomb_term_names=("coul_a",
                                                             "coul_b")),
                          COULOMB_POSITIONS, {"k": (1.0, "kJ/mol")})
    assert report.verdict == "rejected"
    assert "HI-PLG-003" in rejected_codes(report)


def test_reject_unknown_displaced_term():
    decl = demo_decl(energy_channel="electrostatics",
                     displaces_terms=("does_not_exist",))
    report = admit_plugin(parse_declaration(decl),
                          coulomb_system(), COULOMB_POSITIONS, DEMO_PARAMS)
    assert report.verdict == "rejected"
    assert "HI-PLG-003" in rejected_codes(report)


def test_reject_missing_param_value():
    report = admit_plugin(parse_declaration(demo_decl()),
                          two_particle_system(), VACUUM_POSITIONS,
                          {"k": (10.0, "kJ/mol"), "r0": (0.25, "nm")})
    assert report.verdict == "rejected"
    assert "HI-PLG-006" in rejected_codes(report)


def test_reject_unknown_param_value():
    report = admit_plugin(parse_declaration(demo_decl()),
                          two_particle_system(), VACUUM_POSITIONS,
                          {**DEMO_PARAMS, "extra": (1.0, "nm")})
    assert report.verdict == "rejected"
    assert "HI-PLG-006" in rejected_codes(report)


def test_reject_param_dimension_mismatch():
    params = {"k": (10.0, "nm"), "r0": (0.25, "nm"), "w": (0.05, "nm")}
    report = admit_plugin(parse_declaration(demo_decl()),
                          two_particle_system(), VACUUM_POSITIONS, params)
    assert report.verdict == "rejected"
    assert "HI-UNT-001" in rejected_codes(report)


def test_reject_composite_contract_dimension():
    decl = demo_decl(param_contract=[
        {"name": "k", "unit": "kJ/mol/nm**2"},
        {"name": "r0", "unit": "nm"},
        {"name": "w", "unit": "nm"},
    ])
    report = admit_plugin(parse_declaration(decl),
                          two_particle_system(), VACUUM_POSITIONS,
                          {"k": (500.0, "kJ/mol"), "r0": (0.25, "nm"),
                           "w": (0.05, "nm")})
    assert report.verdict == "rejected"
    assert "HI-UNT-001" in rejected_codes(report)


# -------------------------------------------------- schema-stage rejections


def test_reject_dudlambda_out_of_scope():
    with pytest.raises(PluginAdmissionError) as excinfo:
        parse_declaration(demo_decl(provides_dudlambda=True))
    assert excinfo.value.code == "HI-PLG-006"


def test_reject_external_state_out_of_scope():
    with pytest.raises(PluginAdmissionError) as excinfo:
        parse_declaration(demo_decl(has_external_state=True))
    assert excinfo.value.code == "HI-PLG-006"


def test_reject_analytic_requires_forces():
    with pytest.raises(PluginAdmissionError) as excinfo:
        parse_declaration(demo_decl(provides_forces=False))
    assert excinfo.value.code == "HI-PLG-006"


def test_reject_forces_require_differentiability():
    with pytest.raises(PluginAdmissionError) as excinfo:
        parse_declaration(demo_decl(differentiability="none"))
    assert excinfo.value.code == "HI-PLG-006"


def test_reject_malformed_entry_point():
    with pytest.raises(PluginAdmissionError) as excinfo:
        parse_declaration(demo_decl(entry_point="just_a_module"))
    assert excinfo.value.code == "HI-PLG-001"


# -------------------------------------------------- oracle-stage rejections


def test_reject_entry_point_missing_module():
    decl = demo_decl(entry_point="no_such_module_abcxyz:nope")
    report = admit_plugin(parse_declaration(decl),
                          two_particle_system(), VACUUM_POSITIONS,
                          DEMO_PARAMS)
    assert report.verdict == "rejected"
    assert "HI-PLG-005" in rejected_codes(report)
    assert report.stage_reached == "oracle"


def test_reject_entry_point_not_callable(tmp_path):
    entry = write_plugin(tmp_path, "x = 42\n", "not_callable.py", "x")
    decl = demo_decl(**entry)
    report = admit_plugin(parse_declaration(decl),
                          two_particle_system(), VACUUM_POSITIONS,
                          DEMO_PARAMS)
    assert report.verdict == "rejected"
    assert "HI-PLG-005" in rejected_codes(report)


def test_reject_malformed_return(tmp_path):
    body = """
def bad_return(positions, box, params, lambdas):
    return "hello"
"""
    entry = write_plugin(tmp_path, body, "bad_return.py", "bad_return")
    decl = demo_decl(name="bad_return_gaussian", **entry)
    report = admit_plugin(parse_declaration(decl),
                          two_particle_system(), VACUUM_POSITIONS,
                          DEMO_PARAMS)
    assert report.verdict == "rejected"
    assert "HI-PLG-005" in rejected_codes(report)


def test_reject_forces_wrong_shape(tmp_path):
    body = """
import numpy as np

def wrong_shape(positions, box, params, lambdas):
    q = np.asarray(positions, dtype=np.float64)
    return 1.0, np.zeros(3)
"""
    entry = write_plugin(tmp_path, body, "wrong_shape.py", "wrong_shape")
    decl = demo_decl(name="wrong_shape_gaussian", **entry)
    report = admit_plugin(parse_declaration(decl),
                          two_particle_system(), VACUUM_POSITIONS,
                          DEMO_PARAMS)
    assert report.verdict == "rejected"
    assert "HI-PLG-005" in rejected_codes(report)


def test_reject_forces_sign_flip(tmp_path):
    """Correct energies, negated forces: the classic injected defect the
    oracle must catch against finite differences."""
    body = """
import numpy as np

def sign_flipped(positions, box, params, lambdas):
    q = np.asarray(positions, dtype=np.float64)
    r_vec = q[1] - q[0]
    r = float(np.linalg.norm(r_vec))
    k = float(params["k"]); r0 = float(params["r0"]); w = float(params["w"])
    x = (r - r0) / w
    gauss = np.exp(-0.5 * x * x)
    energy = k * gauss
    dUdr = -k * (r - r0) / (w * w) * gauss
    rhat = r_vec / r if r > 0.0 else np.zeros(3)
    f1 = -dUdr * rhat
    f0 = +dUdr * rhat
    forces = np.stack([-f0, -f1])   # sign flipped
    return energy, forces
"""
    entry = write_plugin(tmp_path, body, "sign_flip.py", "sign_flipped")
    decl = demo_decl(name="sign_flipped_gaussian", **entry)
    report = admit_plugin(parse_declaration(decl),
                          two_particle_system(), VACUUM_POSITIONS,
                          DEMO_PARAMS)
    assert report.verdict == "rejected"
    assert "HI-PLG-004" in rejected_codes(report)
    fails = {f.check for f in report.findings if f.status == "fail"}
    assert "force_gradient_consistency" in fails


def test_reject_nondeterministic(tmp_path):
    body = """
import numpy as np

def noisy(positions, box, params, lambdas):
    q = np.asarray(positions, dtype=np.float64)
    energy = float(params["k"]) * float(np.random.normal())
    return energy, np.zeros_like(q)
"""
    entry = write_plugin(tmp_path, body, "noisy.py", "noisy")
    decl = demo_decl(name="noisy_gaussian", **entry)
    report = admit_plugin(parse_declaration(decl),
                          two_particle_system(), VACUUM_POSITIONS,
                          DEMO_PARAMS)
    assert report.verdict == "rejected"
    assert "HI-PLG-004" in rejected_codes(report)
    fails = {f.check for f in report.findings if f.status == "fail"}
    assert "determinism" in fails


def test_reject_nonfinite_energy(tmp_path):
    body = """
import numpy as np

def nan_energy(positions, box, params, lambdas):
    return float("nan")
"""
    entry = write_plugin(tmp_path, body, "nan_energy.py", "nan_energy")
    decl = demo_decl(name="nan_gaussian", provides_forces=False,
                     differentiability="none",
                     role_in_hamiltonian="observable", **entry)
    report = admit_plugin(parse_declaration(decl),
                          two_particle_system(), VACUUM_POSITIONS,
                          DEMO_PARAMS)
    assert report.verdict == "rejected"
    assert "HI-PLG-004" in rejected_codes(report)
    fails = {f.check for f in report.findings if f.status == "fail"}
    assert "outputs_finite" in fails


def test_reject_translation_anchored(tmp_path):
    body = """
import numpy as np

ANCHOR = np.array([0.3, 0.3, 0.3])   # absolute lab-frame anchor

def anchored(positions, box, params, lambdas):
    q = np.asarray(positions, dtype=np.float64)
    k = float(params["k"])
    w = float(params["w"])
    d = q[0] - ANCHOR
    x2 = float(np.dot(d, d)) / (w * w)
    return k * float(np.exp(-0.5 * x2))
"""
    entry = write_plugin(tmp_path, body, "anchored.py", "anchored")
    decl = {
        "schema_version": "0.1",
        "name": "anchored_bead",
        "kind": "energy_term",
        "entry_point": entry["entry_point"],
        "selection_atoms": ["H1"],
        "param_contract": [
            {"name": "k", "unit": "kJ/mol"},
            {"name": "w", "unit": "nm"},
        ],
        "provides_forces": False,
        "differentiability": "none",
        "role_in_hamiltonian": "reweighting",
        "energy_channel": "bias",
    }
    report = admit_plugin(parse_declaration(decl),
                          two_particle_system(), VACUUM_POSITIONS,
                          {"k": (10.0, "kJ/mol"), "w": (0.05, "nm")})
    assert report.verdict == "rejected"
    assert "HI-PLG-004" in rejected_codes(report)
    fails = {f.check for f in report.findings if f.status == "fail"}
    assert "translation_invariance" in fails


def test_reject_no_minimum_image(tmp_path):
    """Same Gaussian but WITHOUT minimum image: under PBC, moving one
    atom by a full box length must change nothing — a raw-distance
    plugin breaks that and must be rejected."""
    body = """
import numpy as np

def raw_distance_bias(positions, box, params, lambdas):
    q = np.asarray(positions, dtype=np.float64)
    r_vec = q[1] - q[0]          # no minimum image
    r = float(np.linalg.norm(r_vec))
    k = float(params["k"]); r0 = float(params["r0"]); w = float(params["w"])
    x = (r - r0) / w
    gauss = np.exp(-0.5 * x * x)
    energy = k * gauss
    dUdr = -k * (r - r0) / (w * w) * gauss
    rhat = r_vec / r if r > 0.0 else np.zeros(3)
    forces = np.stack([+dUdr * rhat, -dUdr * rhat])
    return energy, forces
"""
    entry = write_plugin(tmp_path, body, "raw_dist.py", "raw_distance_bias")
    decl = demo_decl(name="raw_distance_gaussian", **entry)
    report = admit_plugin(parse_declaration(decl),
                          two_particle_system(periodic=True),
                          VACUUM_POSITIONS, DEMO_PARAMS,
                          box=(2.0, 2.0, 2.0))
    assert report.verdict == "rejected"
    fails = {f.check for f in report.findings if f.status == "fail"}
    assert "minimum_image_invariance" in fails


# ------------------------------------------------------------- report shape


def test_report_byte_identical_rerun():
    decl = parse_declaration(demo_decl())
    system = two_particle_system()
    r1 = admit_plugin(decl, system, VACUUM_POSITIONS, DEMO_PARAMS)
    r2 = admit_plugin(decl, system, VACUUM_POSITIONS, DEMO_PARAMS)
    assert r1.to_json() == r2.to_json()


def test_report_is_strict_json():
    report = admit_plugin(parse_declaration(demo_decl()),
                          two_particle_system(), VACUUM_POSITIONS,
                          DEMO_PARAMS)
    parsed = json.loads(report.to_json())  # allow_nan=False in to_json
    assert parsed["plugin_name"] == "gaussian_pair_bias"
    assert parsed["verdict"] == "admitted"
    assert parsed["system_hash"] and parsed["declaration_hash"]


def test_declaration_hash_is_content_sensitive():
    h1 = parse_declaration(demo_decl())
    h2 = parse_declaration(demo_decl(param_contract=[
        {"name": "k", "unit": "kJ/mol", "description": "well depth"},
        {"name": "r0", "unit": "nm"},
        {"name": "w", "unit": "nm"},
    ]))
    from hamiltonianir.plugins.admission import declaration_hash
    assert declaration_hash(h1) != declaration_hash(h2)


def test_positions_shape_error():
    with pytest.raises(PluginAdmissionError) as excinfo:
        admit_plugin(parse_declaration(demo_decl()),
                     two_particle_system(), np.zeros((3, 3)), DEMO_PARAMS)
    assert excinfo.value.code == "HI-EVL-001"
