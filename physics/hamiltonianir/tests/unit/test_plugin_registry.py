"""Plugin registry and retirement (ADR-007): register / check / retire,
field-by-field identity (blocking vs recorded), history kept."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from hamiltonianir.errors import PluginAdmissionError
from hamiltonianir.hir.schema import (BoundaryDoc, ParticleDoc,
                                      PhysicalSystemDoc)
from hamiltonianir.plugins import (admit_plugin, check, parse_declaration,
                                   register, retire)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO = REPO_ROOT / "examples" / "plugins" / "pair_distance_record.py"
DEMO_JSON = REPO_ROOT / "examples" / "plugins" / \
    "pair_distance_record.declaration.json"
PARAMS = {"r_cut": (3.0, "angstrom")}
POS = np.array([[0.1, 0.1, 0.1], [0.3, 0.1, 0.1]])


def system(n=2) -> PhysicalSystemDoc:
    return PhysicalSystemDoc(
        schema_version="0.1", name="registry_test",
        particles=tuple(ParticleDoc(id=f"H{i}", species="H",
                                    mass=(1.008, "u"), charge=(0.0, "e"))
                        for i in range(1, n + 1)),
        boundary=BoundaryDoc(type="vacuum"))


@pytest.fixture
def env(tmp_path):
    data = tmp_path / "input.dat"
    data.write_text("0123456789")
    d = json.loads(DEMO_JSON.read_text())
    d["entry_point"] = f"{DEMO}:build"
    d["config"] = {"label": "H1-H2", "data": str(data)}
    return tmp_path / "registry", d, data


def admitted(d, sys_doc=None):
    decl = parse_declaration(d)
    rep = admit_plugin(decl, sys_doc or system(), POS if sys_doc is None
                       else np.zeros((len(sys_doc.particles), 3)) + POS[0],
                       PARAMS)
    return decl, rep


def test_register_then_check_ok(env):
    reg, d, _ = env
    decl, rep = admitted(d)
    entry = register(reg, decl, system(), rep)
    assert entry["status"] == "admitted"
    res = check(reg, decl.name, decl, system())
    assert res.ok and res.code is None and res.warnings == ()
    blocking = entry["identity"]["blocking"]
    assert blocking["config"]["data"]["size"] == 10
    assert blocking["config"]["label"] == "H1-H2"           # plain values verbatim
    assert set(entry["identity"]["recorded"]["config_mtime_ns"]) == {"config.data"}


def test_rejected_report_cannot_be_registered(env, tmp_path):
    reg, d, _ = env
    p = tmp_path / "bad.py"
    p.write_text("def build(c):\n    return lambda q, b, p, l: {}\n")
    decl, rep = admitted(dict(d, entry_point=f"{p}:build"))
    assert rep.verdict == "rejected"
    with pytest.raises(PluginAdmissionError) as e:
        register(reg, decl, system(), rep)
    assert e.value.code == "HI-PLG-007"


def test_unregistered_is_007(env):
    reg, d, _ = env
    decl = parse_declaration(d)
    res = check(reg, decl.name, decl, system())
    assert not res.ok and res.code == "HI-PLG-007"


def test_declaration_change_blocks_with_named_diff(env):
    reg, d, _ = env
    decl, rep = admitted(d)
    register(reg, decl, system(), rep)
    outs = d["outputs"]
    outs[1] = dict(outs[1], unit="nm")
    res = check(reg, decl.name, parse_declaration(dict(d, outputs=outs)),
                system())
    assert res.code == "HI-PLG-007"
    assert any("declaration.outputs[1].unit" in s for s in res.diffs), res.diffs
    with pytest.raises(PluginAdmissionError):
        res.raise_if_failed()


def test_config_file_size_change_blocks(env):
    reg, d, data = env
    decl, rep = admitted(d)
    register(reg, decl, system(), rep)
    data.write_text("0123456789-more")
    res = check(reg, decl.name, decl, system())
    assert res.code == "HI-PLG-007"
    assert res.diffs == ("config.data.size: 10 != 15",)


def test_config_file_touch_only_warns(env):
    reg, d, data = env
    decl, rep = admitted(d)
    register(reg, decl, system(), rep)
    st = os.stat(data)
    os.utime(data, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    res = check(reg, decl.name, decl, system())
    assert res.ok
    assert len(res.warnings) == 1 and "config_mtime_ns" in res.warnings[0]


def test_package_version_change_only_warns(env):
    reg, d, _ = env
    decl, rep = admitted(d)
    register(reg, decl, system(), rep)
    p = reg / decl.name / "entry.json"
    e = json.loads(p.read_text())
    e["identity"]["recorded"]["environment"]["numpy"] = "0.0.1"
    p.write_text(json.dumps(e))
    res = check(reg, decl.name, decl, system())
    assert res.ok
    assert any("environment.numpy" in w for w in res.warnings)


def test_system_change_blocks(env):
    reg, d, _ = env
    decl, rep = admitted(d)
    register(reg, decl, system(), rep)
    res = check(reg, decl.name, decl, system(n=3))
    assert res.code == "HI-PLG-007"
    assert "system.n_particles: 2 != 3" in res.diffs


def test_retire_then_readmit_keeps_history(env):
    reg, d, _ = env
    decl, rep = admitted(d)
    register(reg, decl, system(), rep)
    retire(reg, decl.name, "not needed any more")
    res = check(reg, decl.name, decl, system())
    assert res.code == "HI-PLG-008" and "not needed any more" in res.message
    entry = json.loads((reg / decl.name / "entry.json").read_text())
    assert entry["status"] == "retired" and entry["declaration"]["name"] == decl.name
    # coming back = new admission + register; the retired entry goes to history
    decl2, rep2 = admitted(d)
    register(reg, decl2, system(), rep2)
    assert check(reg, decl.name, decl2, system()).ok
    hist = [json.loads(l) for l in (reg / decl.name / "history.jsonl").read_text().splitlines()]
    assert [h["action"] for h in hist] == ["admitted", "retired", "superseded", "admitted"]
    assert hist[2]["entry"]["status"] == "retired"


def test_retire_unknown_is_007(env):
    reg, _, _ = env
    with pytest.raises(PluginAdmissionError) as e:
        retire(reg, "nope", "x")
    assert e.value.code == "HI-PLG-007"
