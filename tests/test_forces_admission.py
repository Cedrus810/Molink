"""force_provider 的 HamiltonianIR 准入（H2，ADR-008，2026-12-07）：OpenMM Reference 上端到端。

准入（静态 + oracle 经 molink.forces.admission:evaluator）→ 登记 → `molink run` 核对通过；实例改了 → 拒跑（HI-PLG-007）；
退出 → 拒跑（HI-PLG-008）；没有 admission 块 → 照跑、标 not_admitted。demo_harmonic（拴在 x=0 的外场）做负对照：
平移不变性不过、不登记。
"""
import json
import os

import numpy as np
import pytest

from molink.cli import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_FP = os.path.join(ROOT, "molink", "forces", "manifests", "demo_harmonic.yaml")
DRIVER = "molink.runtime.demo:build_force_provider_md"


def _write_md(d):
    import openmm as mm
    import openmm.app as app
    from molink.runtime.demo import build_force_provider_md
    b = build_force_provider_md({}, {})
    sx = os.path.join(d, "md_system.xml")
    open(sx, "w").write(mm.XmlSerializer.serialize(b["system"]))
    top = app.Topology()
    ch = top.addChain()
    for _ in range(b["system"].getNumParticles()):
        top.addAtom("C", app.element.carbon, top.addResidue("X", ch))
    pdb = os.path.join(d, "md.pdb")
    with open(pdb, "w") as fh:
        app.PDBFile.writeFile(top, np.asarray(b["positions"]) * 10.0 * __import__("openmm").unit.angstrom, fh)
    return sx, pdb


def _setup(tmp_path, builder="_fp_pair_entry:build", manifest=None):
    d = str(tmp_path)
    sx, pdb = _write_md(d)
    if manifest is None:
        import yaml
        m = yaml.safe_load(open(DEMO_FP))
        m["name"] = "pair_chain"
        m["adapter"]["options"]["builder"] = builder
        manifest = os.path.join(d, "pair_chain.yaml")
        yaml.safe_dump(m, open(manifest, "w"), sort_keys=False)
    decl = {"schema_version": "0.3", "name": "pair_chain", "kind": "force_provider",
            "entry_point": "molink.forces.admission:evaluator", "builder": builder,
            "energy_unit": "kJ/mol", "force_unit": "kJ/mol/nm", "position_unit": "nm",
            "periodic": False, "precision": "double", "role_in_hamiltonian": "dynamics",
            "energy_channel": "bonded", "energy_zero": "arbitrary"}
    dp = os.path.join(d, "declaration.json")
    json.dump(decl, open(dp, "w"))
    inst = {"k": 300.0, "force_group": 3,
            "admission": {"registry": os.path.join(d, "registry"), "declaration": dp, "system_xml": sx,
                          "structure": pdb, "evaluate_on": {"platform": "Reference"}}}
    return manifest, inst


def _run(tmp_path, manifest, inst, name):
    ip = os.path.join(str(tmp_path), f"{name}.json")
    json.dump(inst, open(ip, "w"))
    out = os.path.join(str(tmp_path), name)
    rc = main(["run", "--manifest", manifest, "--instance", ip, "--total-steps", "100", "--driver", DRIVER,
               "--out", out])
    return rc, out


def test_admit_register_run_change_retire(tmp_path, capsys):
    from molink.forces.admission import admit
    manifest, inst = _setup(tmp_path)
    rep = admit(manifest, inst)
    assert rep.verdict == "admitted", rep.to_json()
    assert rep.tolerance_policy_id == "plugin_oracle_v1" and rep.measured["max_scaled_force_residual"] < 1e-6
    rc, out = _run(tmp_path, manifest, inst, "ok")
    assert rc == 0
    meta = json.load(open(os.path.join(out, "run.json")))
    assert meta["admission"]["status"] == "admitted" and meta["admission"]["plugin"] == "pair_chain"

    changed = {**inst, "k": 310.0}
    rc, _ = _run(tmp_path, manifest, changed, "changed")
    err = capsys.readouterr().err
    assert rc == 2 and "HI-PLG-007" in err and "config.instance.k" in err

    rc, out = _run(tmp_path, manifest, {**inst, "force_group": 5}, "group")  # force_group 不算身份
    assert rc == 0

    import sys
    sys.path.insert(0, os.path.join(ROOT, "physics", "hamiltonianir", "src"))
    from hamiltonianir.plugins import retire
    retire(inst["admission"]["registry"], "pair_chain", "test")
    rc, _ = _run(tmp_path, manifest, inst, "retired")
    assert rc == 2 and "HI-PLG-008" in capsys.readouterr().err


def test_no_admission_block_runs_unchecked(tmp_path):
    manifest, inst = _setup(tmp_path)
    inst.pop("admission")
    rc, out = _run(tmp_path, manifest, inst, "plain")
    assert rc == 0 and json.load(open(os.path.join(out, "run.json")))["admission"] == {"status": "not_admitted"}


def test_not_registered_refused(tmp_path, capsys):
    manifest, inst = _setup(tmp_path)
    rc, _ = _run(tmp_path, manifest, inst, "unregistered")
    assert rc == 2 and "HI-PLG-007" in capsys.readouterr().err


def test_demo_harmonic_rejected_translation(tmp_path):
    from molink.forces.admission import admit
    manifest, inst = _setup(tmp_path, builder="molink.forces.entries.demo_harmonic:build", manifest=DEMO_FP)
    rep = admit(manifest, inst)
    fails = {f.check: f.code for f in rep.findings if f.status == "fail"}
    assert rep.verdict == "rejected" and fails == {"translation_invariance": "HI-PLG-004"}, rep.to_json()
    assert not os.path.exists(os.path.join(inst["admission"]["registry"], "pair_chain"))


def test_attach_python_entry(tmp_path):
    import openmm as mm
    import yaml
    from molink.forces import OpenMMForceAdapterError, attach
    from molink.forces.admission import AdmissionRefused, admit
    manifest, inst = _setup(tmp_path)
    m = yaml.safe_load(open(manifest))
    s = mm.System()
    for _ in range(8):
        s.addParticle(12.0)
    with pytest.raises(OpenMMForceAdapterError):
        attach(s, m, inst)  # admission 块在、没给 manifest_path
    with pytest.raises(AdmissionRefused):
        attach(s, m, inst, manifest_path=manifest)  # 还没登记
    admit(manifest, inst)
    assert attach(s, m, inst, manifest_path=manifest) == [0]
