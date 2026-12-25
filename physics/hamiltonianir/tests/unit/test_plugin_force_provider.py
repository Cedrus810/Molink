"""force_provider admission (ADR-008, 2026-12-07): schema 0.3, static checks,
oracle through the evaluator factory (numpy example), registry, periodic
import of a force-free OpenMM System."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hamiltonianir.errors import PluginAdmissionError
from hamiltonianir.hir.schema import (BoundaryDoc, ParticleDoc,
                                      PhysicalSystemDoc)
from hamiltonianir.plugins import (admit_force_provider, check,
                                   parse_declaration, register, retire,
                                   tolerance_policy_id)

REPO_ROOT = Path(__file__).resolve().parents[2]
FACTORY = REPO_ROOT / "examples" / "plugins" / "harmonic_chain_force.py"
N = 6
POS = np.column_stack([np.arange(N) * 0.16 + 0.3,
                       0.02 * np.sin(np.arange(N)) + 0.5,
                       0.03 * np.cos(np.arange(N)) + 0.4])
BOX = np.diag([1.2, 1.1, 1.0])
MANIFEST = {"kind": "force_provider",
            "adapter": {"type": "openmm_force",
                        "options": {"builder": "pkg.mod:build"}},
            "physics": {"energy_units": "kJ/mol", "force_units": "kJ/mol/nm",
                        "position_units": "nm",
                        "force_semantics": "conservative_gradient"}}


def decl_dict(**kw):
    d = {"schema_version": "0.3", "name": "chain", "kind": "force_provider",
         "entry_point": f"{FACTORY}:build", "builder": "pkg.mod:build",
         "energy_unit": "kJ/mol", "force_unit": "kJ/mol/nm",
         "position_unit": "nm", "periodic": False, "precision": "double",
         "role_in_hamiltonian": "dynamics", "energy_channel": "bonded",
         "energy_zero": "arbitrary", "config": {"k": 500.0, "r0": 0.15}}
    d.update(kw)
    return d


def system(periodic=False, terms=()):
    b = BoundaryDoc(type="periodic", box_lengths=((1.2, "nm"), (1.1, "nm"),
                                                  (1.0, "nm"))) \
        if periodic else BoundaryDoc(type="vacuum")
    return PhysicalSystemDoc.model_validate({
        "schema_version": "0.2", "name": "fp_test",
        "particles": [{"id": f"a{i}", "species": "C", "mass": [12.0, "u"],
                       "charge": [0.0, "e"]} for i in range(N)],
        "boundary": b.model_dump(mode="json"),
        "semantics": {"periodicity": "orthorhombic_min_image" if periodic
                      else "vacuum"},
        "energy_terms": list(terms)})


def admit(d, sys_doc=None, box=None, manifest=MANIFEST):
    return admit_force_provider(parse_declaration(d), sys_doc or system(),
                                POS, box=box, molink_manifest=manifest)


def failed(rep):
    return {f.check: f.code for f in rep.findings if f.status == "fail"}


def test_admitted_vacuum_and_periodic():
    rep = admit(decl_dict())
    assert rep.verdict == "admitted", rep.to_json()
    assert rep.tolerance_policy_id == "plugin_oracle_v1"
    assert rep.measured["max_scaled_force_residual"] < 1e-6
    rep = admit(decl_dict(periodic=True), system(periodic=True), box=BOX)
    assert rep.verdict == "admitted", rep.to_json()
    assert "minimum_image_relative_shift" in rep.measured


@pytest.mark.parametrize("defect,check_name", [
    ("flip_forces", "force_gradient_consistency"),
    ("anchor", "translation_invariance"),
    ("noise", "determinism")])
def test_oracle_rejects(defect, check_name):
    rep = admit(decl_dict(config={"k": 500.0, "r0": 0.15, "defect": defect}))
    assert rep.verdict == "rejected" and rep.stage_reached == "oracle"
    assert failed(rep).get(check_name) == "HI-PLG-004"


def test_static_rejects():
    rep = admit(decl_dict(periodic=True))  # vacuum system
    assert failed(rep) == {"periodicity_matches_system": "HI-SEM-001"}
    rep = admit(decl_dict(builder="other.mod:build"))
    assert failed(rep) == {"molink_manifest_builder": "HI-PLG-006"}
    bad = {**MANIFEST, "physics": {**MANIFEST["physics"],
                                   "energy_units": "kcal/mol"}}
    rep = admit(decl_dict(), manifest=bad)
    assert failed(rep) == {"molink_manifest_units": "HI-UNT-001"}
    rep = admit(decl_dict(displaces_terms=["no_such_term"]))
    assert failed(rep) == {"displaced_terms_exist": "HI-PLG-003"}
    rep = admit(decl_dict(), manifest=None)
    assert rep.verdict == "admitted"  # consistency check not_applicable
    assert any(f.check == "molink_manifest_consistency"
               and f.status == "not_applicable" for f in rep.findings)


def test_schema_rejects():
    for bad in (dict(energy_unit="kcal/mol"), dict(precision="half"),
                dict(builder="nocolon"), dict(energy_zero="whatever"),
                dict(extra_field=1)):
        with pytest.raises(PluginAdmissionError) as e:
            parse_declaration(decl_dict(**bad))
        assert e.value.code == "HI-PLG-001"
    d = decl_dict()
    del d["energy_zero"]  # a missing declaration field is a rejection
    with pytest.raises(PluginAdmissionError):
        parse_declaration(d)


def test_uncalibrated_gpu_policy_never_passes(monkeypatch, tmp_path):
    rep = admit(decl_dict(precision="single"))
    assert rep.tolerance_policy_id == "force_provider_gpu_v4"
    import hamiltonianir.plugins.oracle as oracle
    import json
    pol = json.loads(oracle.FORCE_GPU_POLICY_PATH.read_text())
    if pol["threshold"] is None:  # before calibration (ADR-008 §4)
        assert rep.verdict == "rejected"
        assert "tolerance policy has no calibrated limit" in rep.to_json()


def test_registry_loop(tmp_path):
    reg = tmp_path / "registry"
    decl = parse_declaration(decl_dict())
    rep = admit(decl_dict())
    register(reg, decl, system(), rep)
    assert check(reg, "chain", decl, system()).ok
    assert tolerance_policy_id(decl) == "plugin_oracle_v1"
    changed = parse_declaration(decl_dict(config={"k": 400.0, "r0": 0.15}))
    res = check(reg, "chain", changed, system())
    assert not res.ok and res.code == "HI-PLG-007"
    assert any(x.startswith("config.k") for x in res.diffs), res.diffs
    res = check(reg, "chain", parse_declaration(
        decl_dict(energy_zero="interaction_only")), system())
    assert not res.ok and any("energy_zero" in x for x in res.diffs)
    retire(reg, "chain", "test")
    res = check(reg, "chain", decl, system())
    assert not res.ok and res.code == "HI-PLG-008"


def test_evaluation_refuses_force_provider():
    from hamiltonianir.plugins import evaluate_with_plugins
    decl = parse_declaration(decl_dict())
    rep = admit(decl_dict())
    with pytest.raises(PluginAdmissionError) as e:
        evaluate_with_plugins(system(), POS, [(decl, rep, {})])
    assert e.value.code == "HI-PLG-006"


def test_periodic_import_without_energy_terms():
    openmm = pytest.importorskip("openmm")
    app = pytest.importorskip("openmm.app")
    from hamiltonianir.errors import UnsupportedFeatureError
    from hamiltonianir.importers.openmm_system import from_openmm
    top = app.Topology()
    ch = top.addChain()
    for _ in range(N):
        top.addAtom("C", app.element.carbon, top.addResidue("X", ch))

    def make(nb=None, box=((1.2, 0, 0), (0, 1.1, 0), (0, 0, 1.0))):
        s = openmm.System()
        for _ in range(N):
            s.addParticle(12.0)
        s.setDefaultPeriodicBoxVectors(*[openmm.Vec3(*v) for v in box])
        if nb is not None:
            f = openmm.NonbondedForce()
            f.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic)
            for _ in range(N):
                f.addParticle(nb, 0.3, 0.0)
            s.addForce(f)
        return s

    doc, _, rep = from_openmm(make(), top, POS, periodic=True)
    sd = PhysicalSystemDoc.model_validate(doc)
    assert sd.boundary.type == "periodic" and sd.energy_terms == ()
    doc, _, rep = from_openmm(make(nb=0.0), top, POS)  # zero NB: PBC, no term
    assert doc["boundary"]["box_lengths"][2] == [1.0, "nm"]
    assert rep["ignored_forces"] == ["NonbondedForce"]
    with pytest.raises(UnsupportedFeatureError):
        from_openmm(make(nb=0.5), top, POS)  # charged: has an energy term
    with pytest.raises(UnsupportedFeatureError):
        from_openmm(make(box=((1.2, 0, 0), (0.3, 1.1, 0), (0, 0, 1.0))),
                    top, POS, periodic=True)
    doc, _, _ = from_openmm(make(), top, POS)  # no forces, no flag: vacuum
    assert doc["boundary"] == {"type": "vacuum"}



def test_large_offset_no_longer_hides_energy_errors():
    """force_provider_gpu_v4(2026-12-16):能量加 1e8 kJ/mol 的常数后,v3 的相对检查(|dE| / |E|)放过 0.05 kJ/mol 级的
    重复求值扰动和外场漂移;与常数无关的检查(力等效 1.5|dE| / (h·max|F|),限值 = 已标定的 FD 阈值)拦下。
    外场漂移这一例只有新的平移检查能拦(力与能量自洽,FD 查不出)。
    干净的模块加同样的常数照常准入。"""
    def fails(rep):
        return {f.check for f in rep.findings if f.status == "fail"}
    rep = admit(decl_dict(precision="single", config={"k": 500.0, "r0": 0.15, "offset": 1e8}))
    assert rep.tolerance_policy_id == "force_provider_gpu_v4" and rep.verdict == "admitted", fails(rep)
    assert rep.measured["translation_offset_free"] < 1e-3
    rep = admit(decl_dict(precision="single", config={"k": 500.0, "r0": 0.15, "offset": 1e8,
                                                      "defect": "offset_noise"}))
    # 每次调用都变的能量也会让 FD、平移检查失败;要点是 v3 的相对重复性检查放过了它
    assert "determinism_energy_offset_free" in fails(rep) and "determinism_energy" not in fails(rep), fails(rep)
    rep = admit(decl_dict(precision="single", config={"k": 500.0, "r0": 0.15, "offset": 1e8,
                                                      "defect": "offset_drift"}))
    # 外场的力也带上了:FD 查不出;v3 的相对平移检查(÷ 1e8)也放过,只有与常数无关的平移检查拦下
    assert fails(rep) == {"translation_invariance_offset_free"}, fails(rep)


def test_virial_and_atom_energies():
    """MOLINK ABI v1 quantities (2026-12-22): checked when the evaluator offers them, absent otherwise."""
    cfg = {"k": 500.0, "r0": 0.15, "quantities": True}

    def run(**kw):
        return admit(decl_dict(periodic=True, config={**cfg, **kw}), system(periodic=True), box=BOX)
    rep = run()
    assert rep.verdict == "admitted", rep.to_json()
    assert rep.measured["virial_max_scaled_residual"] < 1e-7
    assert rep.measured["virial_components_checked"] == 6
    assert rep.measured["atom_energies_sum_relative"] < 1e-12
    assert set(failed(run(defect="virial_sign"))) == {"virial_gradient_consistency"}
    assert set(failed(run(defect="virial_antisym"))) == {"virial_symmetry"}
    assert set(failed(run(defect="atom_energy_missing"))) == {"atom_energies_sum"}
    rep = admit(decl_dict(periodic=True), system(periodic=True), box=BOX)
    assert "virial" not in rep.measured
