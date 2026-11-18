"""Plugin evaluation integration (chassis P2, ADR-004 / semantics §7a).

Covers: hand-computed plugin energy, observable-vs-reweighting role
enforcement in totals, displacement composition (plugin == native
coulomb to machine precision), stale-admission refusal (HI-PLG-007),
double displacement conflict (HI-PLG-006), plugin exception wrapping
(HI-PLG-005), PBC forces vs finite differences, and the CLI admit /
evaluate --plugin paths.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from hamiltonianir.backends.numpy_ref import NumPyReferenceInterpreter
from hamiltonianir.cli.main import cli
from hamiltonianir.derivatives import fd_gradient, scaled_residual
from hamiltonianir.errors import PluginAdmissionError
from hamiltonianir.hir.core import PhysicalSystem
from hamiltonianir.hir.schema import (
    BoundaryDoc,
    ParticleDoc,
    PhysicalSystemDoc,
    SemanticsDoc,
)
from hamiltonianir.plugins import (admit_plugin, evaluate_with_plugins,
                                   parse_declaration)

DEMO_PLUGIN = Path(__file__).resolve().parents[2] / "examples" / "plugins" \
    / "gaussian_pair_bias.py"

DEMO_PARAMS = {"k": (10.0, "kJ/mol"), "r0": (0.25, "nm"), "w": (0.05, "nm")}

VACUUM_POSITIONS = np.array([[0.1, 0.1, 0.1],
                             [0.3, 0.1, 0.1]])

CHARGES = (0.4, -0.2, 0.3, -0.1)
COULOMB_POSITIONS = np.array([[0.2, 0.2, 0.2],
                              [0.5, 0.2, 0.2],
                              [0.2, 0.6, 0.2],
                              [0.6, 0.6, 0.5]])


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


def two_particle_system(*, periodic=False, extra_ids=()) -> PhysicalSystemDoc:
    particles = [
        ParticleDoc(id="H1", species="H", mass=(1.008, "u"),
                    charge=(0.0, "e")),
        ParticleDoc(id="H2", species="H", mass=(1.008, "u"),
                    charge=(0.0, "e")),
    ]
    for i, pid in enumerate(extra_ids):
        particles.append(ParticleDoc(id=pid, species="C",
                                     mass=(12.011, "u"), charge=(0.0, "e")))
    return PhysicalSystemDoc(
        schema_version="0.1", name="eval_test",
        particles=tuple(particles),
        boundary=BoundaryDoc(type="periodic",
                             box_lengths=((2.0, "nm"),) * 3) if periodic
        else BoundaryDoc(type="vacuum"),
        semantics=SemanticsDoc(periodicity="orthorhombic_min_image")
        if periodic else SemanticsDoc(),
    )


def coulomb_system() -> PhysicalSystemDoc:
    from hamiltonianir.hir.schema import (EnergyTermDoc, SelectionDoc)
    particles = tuple(
        ParticleDoc(id=f"P{i}", species="C", mass=(12.011, "u"),
                    charge=(q, "e"))
        for i, q in enumerate(CHARGES, start=1)
    )
    terms = (EnergyTermDoc(name="coul", operator="coulomb_direct",
                           selection=SelectionDoc(kind="all_pairs"),
                           parameter_refs=()),)
    return PhysicalSystemDoc(
        schema_version="0.1", name="coulomb_eval_test",
        particles=particles,
        boundary=BoundaryDoc(type="vacuum"),
        energy_terms=terms,
    )


ES_PLUGIN_BODY = """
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
            energy += KE * charges[i] * charges[j] / r
            fij = KE * charges[i] * charges[j] * d / r ** 3
            forces[j] += fij
            forces[i] -= fij
    return energy, forces
"""

CHARGE_PARAMS = {f"q{i}": (q, "e") for i, q in enumerate(CHARGES)}


def admit_es_replacement(tmp_path, system, name="electrostatics_replacement",
                         displaces=("coul",)):
    path = tmp_path / f"{name}.py"
    path.write_text(ES_PLUGIN_BODY)
    decl = parse_declaration({
        "schema_version": "0.1",
        "name": name,
        "kind": "energy_term",
        "entry_point": f"{path}:electrostatics_replacement",
        "param_contract": [{"name": f"q{i}", "unit": "e"}
                           for i in range(4)],
        "provides_forces": True,
        "differentiability": "analytic",
        "role_in_hamiltonian": "dynamics",
        "energy_channel": "electrostatics",
        "displaces_terms": tuple(displaces),
    })
    admission = admit_plugin(decl, system, COULOMB_POSITIONS, CHARGE_PARAMS)
    assert admission.verdict == "admitted", admission.to_json()
    return decl, admission


# ---------------------------------------------------------------- values


def test_hand_computed_energy_and_presence():
    decl = parse_declaration(demo_decl())
    admission = admit_plugin(decl, two_particle_system(), VACUUM_POSITIONS,
                             DEMO_PARAMS)
    ev = evaluate_with_plugins(two_particle_system(), VACUUM_POSITIONS,
                               [(decl, admission, DEMO_PARAMS)])
    expected = 10.0 * float(np.exp(-0.5))   # r = 0.2, x = -1
    assert ev.report.total_energy == pytest.approx(expected, rel=1e-14)
    term = ev.report.term("gaussian_pair_bias")
    assert term.operator == "plugin"
    assert ev.displaced_terms == ()
    assert ev.observable_terms == ()


def test_reweighting_enters_totals_forces_match_fd():
    decl = parse_declaration(demo_decl())
    system = two_particle_system()
    admission = admit_plugin(decl, system, VACUUM_POSITIONS, DEMO_PARAMS)
    ev = evaluate_with_plugins(system, VACUUM_POSITIONS,
                               [(decl, admission, DEMO_PARAMS)])
    assert ev.report.total_energy == pytest.approx(
        ev.report.term("gaussian_pair_bias").energy, rel=1e-15)

    def total_energy_fn(q):
        return evaluate_with_plugins(
            system, q, [(decl, admission, DEMO_PARAMS)]).report.total_energy

    fd = fd_gradient(VACUUM_POSITIONS, total_energy_fn)
    residual = scaled_residual(ev.report.forces, -fd)
    assert residual < 1e-6


def test_observable_reported_but_excluded_from_totals():
    decl = parse_declaration(demo_decl(role_in_hamiltonian="observable"))
    system = two_particle_system()
    admission = admit_plugin(decl, system, VACUUM_POSITIONS, DEMO_PARAMS)
    ev = evaluate_with_plugins(system, VACUUM_POSITIONS,
                               [(decl, admission, DEMO_PARAMS)])
    assert "gaussian_pair_bias" in ev.observable_terms
    assert ev.report.total_energy == 0.0            # no native terms
    assert float(np.max(np.abs(ev.report.forces))) == 0.0
    # the observable value is still reported per-term
    assert ev.report.term("gaussian_pair_bias").energy > 0.0


def test_displaced_coulomb_matches_native_to_machine_precision(tmp_path):
    system = coulomb_system()
    decl, admission = admit_es_replacement(tmp_path, system)
    native = NumPyReferenceInterpreter(
        PhysicalSystem.from_doc(system)).evaluate(COULOMB_POSITIONS, {})
    ev = evaluate_with_plugins(system, COULOMB_POSITIONS,
                               [(decl, admission, CHARGE_PARAMS)])
    assert ev.displaced_terms == ("coul",)
    assert ev.report.total_energy == pytest.approx(native.total_energy,
                                                   rel=1e-12)
    assert np.allclose(ev.report.forces, native.forces, rtol=0, atol=1e-12)


def test_pbc_composition_forces_match_fd():
    decl = parse_declaration(demo_decl())
    system = two_particle_system(periodic=True)
    admission = admit_plugin(decl, system, VACUUM_POSITIONS, DEMO_PARAMS,
                             box=(2.0, 2.0, 2.0))
    ev = evaluate_with_plugins(system, VACUUM_POSITIONS,
                               [(decl, admission, DEMO_PARAMS)])
    # the box comes from the system document; sanity check against FD
    def total_energy_fn(q):
        return evaluate_with_plugins(
            system, q, [(decl, admission, DEMO_PARAMS)]).report.total_energy

    fd = fd_gradient(VACUUM_POSITIONS, total_energy_fn)
    assert scaled_residual(ev.report.forces, -fd) < 1e-6


# ------------------------------------------------------------ stale gates


def test_stale_system_refused():
    decl = parse_declaration(demo_decl())
    admission = admit_plugin(decl, two_particle_system(), VACUUM_POSITIONS,
                             DEMO_PARAMS)
    changed = two_particle_system(extra_ids=("C3",))
    with pytest.raises(PluginAdmissionError) as excinfo:
        evaluate_with_plugins(changed, np.vstack([
            VACUUM_POSITIONS, [[0.5, 0.5, 0.5]]]),
            [(decl, admission, DEMO_PARAMS)])
    assert excinfo.value.code == "HI-PLG-007"


def test_stale_declaration_refused():
    decl = parse_declaration(demo_decl())
    system = two_particle_system()
    admission = admit_plugin(decl, system, VACUUM_POSITIONS, DEMO_PARAMS)
    decl2 = parse_declaration(demo_decl(
        param_contract=[
            {"name": "k", "unit": "kJ/mol", "description": "changed"},
            {"name": "r0", "unit": "nm"},
            {"name": "w", "unit": "nm"},
        ]))
    with pytest.raises(PluginAdmissionError) as excinfo:
        evaluate_with_plugins(system, VACUUM_POSITIONS,
                              [(decl2, admission, DEMO_PARAMS)])
    assert excinfo.value.code == "HI-PLG-007"


def test_rejected_report_refused():
    decl = parse_declaration(demo_decl(selection_atoms=["H1", "X9"]))
    system = two_particle_system()
    admission = admit_plugin(decl, system, VACUUM_POSITIONS, DEMO_PARAMS)
    assert admission.verdict == "rejected"
    with pytest.raises(PluginAdmissionError) as excinfo:
        evaluate_with_plugins(system, VACUUM_POSITIONS,
                              [(decl, admission, DEMO_PARAMS)])
    assert excinfo.value.code == "HI-PLG-007"


def test_double_displacement_conflict(tmp_path):
    system = coulomb_system()
    decl_a, adm_a = admit_es_replacement(tmp_path, system,
                                         name="es_a")
    decl_b, adm_b = admit_es_replacement(tmp_path, system,
                                         name="es_b")
    with pytest.raises(PluginAdmissionError) as excinfo:
        evaluate_with_plugins(system, COULOMB_POSITIONS,
                              [(decl_a, adm_a, CHARGE_PARAMS),
                               (decl_b, adm_b, CHARGE_PARAMS)])
    assert excinfo.value.code == "HI-PLG-006"


def test_plugin_exception_wrapped_at_evaluation(tmp_path):
    body = """
import numpy as np

def picky(positions, box, params, lambdas):
    q = np.asarray(positions, dtype=np.float64)
    r_vec = q[1] - q[0]
    r = float(np.linalg.norm(r_vec))
    if r > 0.25:
        raise RuntimeError("distance out of my validated range")
    k = float(params["k"]); r0 = float(params["r0"]); w = float(params["w"])
    x = (r - r0) / w
    return k * float(np.exp(-0.5 * x * x)), None
"""
    path = tmp_path / "picky.py"
    path.write_text(body)
    decl = parse_declaration(demo_decl(
        name="picky_gaussian", entry_point=f"{path}:picky",
        provides_forces=False, differentiability="none"))
    system = two_particle_system()
    admission = admit_plugin(decl, system, VACUUM_POSITIONS, DEMO_PARAMS)
    assert admission.verdict == "admitted"      # probe distance is 0.2
    far = np.array([[0.1, 0.1, 0.1], [0.5, 0.1, 0.1]])   # distance 0.4
    with pytest.raises(PluginAdmissionError) as excinfo:
        evaluate_with_plugins(system, far,
                              [(decl, admission, DEMO_PARAMS)])
    assert excinfo.value.code == "HI-PLG-005"


# ------------------------------------------------------------------- CLI


def _write_system_json(tmp_path: Path, doc: PhysicalSystemDoc) -> str:
    path = tmp_path / "system.json"
    path.write_text(json.dumps(doc.model_dump(mode="json")),
                    encoding="utf-8")
    return str(path)


def _write_decl_json(tmp_path: Path, decl: dict) -> str:
    path = tmp_path / "declaration.json"
    path.write_text(json.dumps(decl), encoding="utf-8")
    return str(path)


def test_cli_admit_demo(tmp_path):
    system_file = _write_system_json(tmp_path, two_particle_system())
    decl_file = _write_decl_json(tmp_path, demo_decl())
    result = CliRunner().invoke(cli, [
        "admit", decl_file, system_file,
        "--param", "k=10.0:kJ/mol", "--param", "r0=0.25:nm",
        "--param", "w=0.05:nm",
    ])
    assert result.exit_code == 0, result.output
    assert "admitted" in result.output


def test_cli_admit_rejected_exit_1(tmp_path):
    system_file = _write_system_json(tmp_path, two_particle_system())
    decl_file = _write_decl_json(tmp_path, demo_decl(
        selection_atoms=["H1", "X9"]))
    result = CliRunner().invoke(cli, [
        "admit", decl_file, system_file,
        "--param", "k=10.0:kJ/mol", "--param", "r0=0.25:nm",
        "--param", "w=0.05:nm",
    ])
    assert result.exit_code == 1
    combined = result.output + (result.stderr or "")
    assert "HI-REF-003" in combined


def test_cli_admit_json_report(tmp_path):
    system_file = _write_system_json(tmp_path, two_particle_system())
    decl_file = _write_decl_json(tmp_path, demo_decl())
    result = CliRunner().invoke(cli, [
        "admit", decl_file, system_file, "--json",
        "--param", "k=10.0:kJ/mol", "--param", "r0=0.25:nm",
        "--param", "w=0.05:nm",
    ])
    assert result.exit_code == 0
    parsed = json.loads(result.output)
    assert parsed["verdict"] == "admitted"


def test_cli_evaluate_with_plugin(tmp_path):
    system_file = _write_system_json(tmp_path, two_particle_system())
    decl_file = _write_decl_json(tmp_path, demo_decl())
    result = CliRunner().invoke(cli, [
        "evaluate", system_file, "--plugin", decl_file,
        "--plugin-param", "k=10.0:kJ/mol", "--plugin-param", "r0=0.25:nm",
        "--plugin-param", "w=0.05:nm",
        "--positions", _write_positions_json(tmp_path),
    ])
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    assert out["plugin"]["name"] == "gaussian_pair_bias"
    assert "gaussian_pair_bias" in out["term_energies"]
    expected = 10.0 * float(np.exp(-0.5))
    assert out["total_energy"] == pytest.approx(expected, rel=1e-12)


def test_cli_evaluate_plugin_rejected_exit_1(tmp_path):
    system_file = _write_system_json(tmp_path, two_particle_system())
    decl_file = _write_decl_json(tmp_path, demo_decl(
        selection_atoms=["H1", "X9"]))
    result = CliRunner().invoke(cli, [
        "evaluate", system_file, "--plugin", decl_file,
        "--plugin-param", "k=10.0:kJ/mol", "--plugin-param", "r0=0.25:nm",
        "--plugin-param", "w=0.05:nm",
    ])
    assert result.exit_code == 1
    combined = result.output + (result.stderr or "")
    assert "HI-REF-003" in combined


def _write_positions_json(tmp_path: Path) -> str:
    path = tmp_path / "positions.json"
    path.write_text(json.dumps(VACUUM_POSITIONS.tolist()), encoding="utf-8")
    return str(path)
