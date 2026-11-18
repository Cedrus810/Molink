"""observable_record plugins (ADR-006): schema, static checks (incl.
consistency with the MOLINK manifest), oracle (contract, finiteness,
determinism, per-field translation gate), exclusion from
evaluate_with_plugins, report reproducibility. v0.1 energy_term behavior
is covered unchanged by test_plugin_admission.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hamiltonianir.errors import PluginAdmissionError
from hamiltonianir.hir.schema import (BoundaryDoc, ParticleDoc,
                                      PhysicalSystemDoc)
from hamiltonianir.plugins import (ObservablePluginDoc, admit_plugin,
                                   evaluate_with_plugins, parse_declaration)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO = REPO_ROOT / "examples" / "plugins" / "pair_distance_record.py"
DEMO_JSON = REPO_ROOT / "examples" / "plugins" / \
    "pair_distance_record.declaration.json"
PARAMS = {"r_cut": (3.0, "angstrom")}          # 0.3 nm canonical
POS = np.array([[0.1, 0.1, 0.1], [0.3, 0.1, 0.1]])   # r = 0.2 nm < cut
MANIFEST_FIELDS = {"r": "nm", "r_angstrom": "angstrom", "n_within": "1",
                   "close": "bool"}          # 'note' is a runtime column


def decl(**overrides) -> dict:
    d = json.loads(DEMO_JSON.read_text())
    d["entry_point"] = f"{DEMO}:build"
    d.update(overrides)
    return d


def system() -> PhysicalSystemDoc:
    return PhysicalSystemDoc(
        schema_version="0.1", name="observable_test",
        particles=(
            ParticleDoc(id="H1", species="H", mass=(1.008, "u"),
                        charge=(0.0, "e")),
            ParticleDoc(id="H2", species="H", mass=(1.008, "u"),
                        charge=(0.0, "e")),
        ),
        boundary=BoundaryDoc(type="vacuum"))


def admit(d=None, **kw):
    return admit_plugin(parse_declaration(d or decl()), system(), POS,
                        PARAMS, **kw)


def plugin_file(tmp_path: Path, body: str) -> str:
    p = tmp_path / "obs_plugin.py"
    p.write_text("import numpy as np\n" + body)
    return f"{p}:build"


def failing(report) -> dict:
    return {f.check: f.code for f in report.findings if f.status == "fail"}


# ------------------------------------------------------------- admitted

def test_demo_admitted_with_manifest():
    r = admit(molink_fields=MANIFEST_FIELDS, runtime_columns=("note",))
    assert r.verdict == "admitted", r.to_json()
    st = {f.check: f.status for f in r.findings}
    assert st["molink_manifest_fields"] == "pass"
    assert st["molink_manifest_units"] == "pass"
    assert st["determinism"] == "pass"
    assert st["translation_invariance"] == "pass"
    assert r.measured["translation_relative_shift"] <= 1e-10


def test_without_manifest_consistency_is_not_applicable():
    r = admit()
    assert r.verdict == "admitted"
    st = {f.check: f.status for f in r.findings}
    assert st["molink_manifest_consistency"] == "not_applicable"


def test_report_byte_identical():
    a = admit(molink_fields=MANIFEST_FIELDS, runtime_columns=("note",))
    b = admit(molink_fields=MANIFEST_FIELDS, runtime_columns=("note",))
    assert a.to_json() == b.to_json()


def test_parse_dispatch_and_role():
    d = parse_declaration(decl())
    assert isinstance(d, ObservablePluginDoc)
    assert d.role_in_hamiltonian == "observable"


# --------------------------------------------------------------- schema

@pytest.mark.parametrize("bad", [
    {"schema_version": "0.1"},
    {"outputs": []},
    {"outputs": [{"name": "r", "kind": "quantity", "unit": "nm"},
                 {"name": "r", "kind": "count"}]},
    {"outputs": [{"name": "r", "kind": "quantity"}]},             # no unit
    {"outputs": [{"name": "c", "kind": "flag", "unit": "bool"}]},  # unit on flag
    {"provides_forces": False},                                   # energy-term field
    {"role_in_hamiltonian": "observable"},                        # fixed, not author-set
    {"entry_point": "no_colon"},
])
def test_schema_rejections(bad):
    with pytest.raises(PluginAdmissionError) as e:
        parse_declaration(decl(**bad))
    assert e.value.code == "HI-PLG-001"


def test_v01_energy_term_path_unchanged_by_dispatch():
    # an energy_term doc still parses through PluginDoc (kind dispatch)
    from hamiltonianir.plugins import PluginDoc
    d = parse_declaration({
        "schema_version": "0.1", "name": "x", "kind": "energy_term",
        "entry_point": "m:f", "provides_forces": False,
        "differentiability": "none", "role_in_hamiltonian": "observable",
        "energy_channel": "custom"})
    assert isinstance(d, PluginDoc)


# --------------------------------------------------------------- static

def test_unparseable_output_unit_rejected():
    outs = decl()["outputs"]
    outs[0] = {"name": "r", "kind": "quantity", "unit": "bool"}
    r = admit(decl(outputs=outs))
    assert r.verdict == "rejected" and r.stage_reached == "static"
    assert failing(r)["output_units_parse"] == "HI-UNT-002"


def test_manifest_A2_is_ampere_squared_and_rejected():
    # ADR-006 consequences: 'A^2' parses as ampere**2, not Å²
    outs = decl()["outputs"] + [{"name": "sasa", "kind": "quantity",
                                 "unit": "angstrom**2"}]
    fields = dict(MANIFEST_FIELDS, sasa="A^2")
    r = admit(decl(outputs=outs), molink_fields=fields,
              runtime_columns=("note",))
    assert r.verdict == "rejected" and r.stage_reached == "static"
    assert failing(r) == {"molink_manifest_units": "HI-UNT-001"}
    # with 'angstrom**2' the static stage passes (the demo callable does not
    # return 'sasa', so the oracle then rejects it — not this test's subject)
    ok = admit(decl(outputs=outs), molink_fields=dict(fields,
               sasa="angstrom**2"), runtime_columns=("note",))
    assert ok.stage_reached == "oracle"
    assert all(f.status != "fail" for f in ok.findings if f.stage == "static")


def test_manifest_field_set_mismatch_rejected():
    fields = dict(MANIFEST_FIELDS)
    del fields["close"]
    fields["extra"] = "nm"
    r = admit(molink_fields=fields, runtime_columns=("note",))
    assert failing(r)["molink_manifest_fields"] == "HI-PLG-006"


def test_manifest_unit_scale_mismatch_rejected():
    # same dimension, different scale: nm declared, angstrom in manifest
    r = admit(molink_fields=dict(MANIFEST_FIELDS, r="angstrom"),
              runtime_columns=("note",))
    assert failing(r) == {"molink_manifest_units": "HI-UNT-001"}


def test_unknown_selection_rejected():
    r = admit(decl(selection_atoms=["H1", "H9"]))
    assert failing(r)["selection_resolves"] == "HI-REF-003"


def test_molink_fields_on_energy_term_is_a_caller_error():
    v01 = parse_declaration({
        "schema_version": "0.1", "name": "x", "kind": "energy_term",
        "entry_point": "m:f", "provides_forces": False,
        "differentiability": "none", "role_in_hamiltonian": "observable",
        "energy_channel": "custom"})
    with pytest.raises(PluginAdmissionError) as e:
        admit_plugin(v01, system(), POS, {}, molink_fields={})
    assert e.value.code == "HI-PLG-006"


# --------------------------------------------------------------- oracle

FIELDS_CODE = '''
def build(config):
    def f(q, box, params, lam):
        r = float(np.linalg.norm(q[1] - q[0]))
        out = {"r": r, "r_angstrom": r * 10.0, "n_within": 1, "close": True,
               "note": None}
        BODY
        return out
    return f
'''


def oracle_case(tmp_path, body):
    ep = plugin_file(tmp_path, FIELDS_CODE.replace("BODY", body))
    return admit(decl(entry_point=ep))


def test_missing_key_is_contract_violation(tmp_path):
    r = oracle_case(tmp_path, 'del out["close"]')
    assert failing(r) == {"callable_contract": "HI-PLG-005"}


def test_wrong_type_is_contract_violation(tmp_path):
    r = oracle_case(tmp_path, 'out["n_within"] = 1.0')
    assert failing(r) == {"callable_contract": "HI-PLG-005"}


def test_none_in_non_nullable_is_contract_violation(tmp_path):
    r = oracle_case(tmp_path, 'out["r"] = None')
    assert failing(r) == {"callable_contract": "HI-PLG-005"}


def test_numpy_scalars_accepted(tmp_path):
    r = oracle_case(tmp_path, 'out["r"] = np.float32(out["r"]); '
                              'out["n_within"] = np.int64(1); '
                              'out["close"] = np.bool_(True)')
    assert r.verdict == "admitted", r.to_json()


def test_nonfinite_rejected(tmp_path):
    r = oracle_case(tmp_path, 'out["r_angstrom"] = float("nan")')
    assert failing(r) == {"finiteness": "HI-PLG-004"}


def test_nondeterminism_rejected(tmp_path):
    ep =plugin_file(tmp_path, '''
_n = [0]
def build(config):
    def f(q, box, params, lam):
        _n[0] += 1
        r = float(np.linalg.norm(q[1] - q[0]))
        return {"r": r, "r_angstrom": r * 10.0, "n_within": _n[0],
                "close": True, "note": None}
    return f
''')
    r = admit(decl(entry_point=ep))
    assert failing(r) == {"determinism": "HI-PLG-004"}


def test_lab_frame_anchoring_rejected(tmp_path):
    r = oracle_case(tmp_path, 'out["r"] = float(q[0, 0])')
    assert failing(r) == {"translation_invariance": "HI-PLG-004"}
    assert "r" in r.measured["translation_relative_shift_per_field"]


def test_factory_failure_is_contract_violation(tmp_path):
    ep = plugin_file(tmp_path, '''
def build(config):
    raise RuntimeError("cannot build")
''')
    r = admit(decl(entry_point=ep))
    assert failing(r) == {"callable_contract": "HI-PLG-005"}


# ----------------------------------------------------------- evaluation

def test_observable_record_not_evaluable_as_energy_term():
    d = parse_declaration(decl())
    rep = admit_plugin(d, system(), POS, PARAMS)
    with pytest.raises(PluginAdmissionError) as e:
        evaluate_with_plugins(system(), POS, [(d, rep, PARAMS)])
    assert e.value.code == "HI-PLG-006"
