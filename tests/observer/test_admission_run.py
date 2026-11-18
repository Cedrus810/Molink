"""`molink run` observer 路径的 HamiltonianIR 准入核对(施工计划 docs/PLAN_2026-11-18_H1_ADMISSION_LOOP.md H1-5;
HamiltonianIR ADR-007;用户 2026-11-18 选"可选")。口径:

  * 实例不写 admission 块:照跑,meta.json 标 {"status": "not_admitted"};
  * 已准入、已登记、身份没变:照跑,meta.json 标 admitted;
  * 没登记 → 退出码 2(HI-PLG-007);已退出 → 2(HI-PLG-008);阻断类身份变了(module.config 的值)→ 2(HI-PLG-007)。

准入走真的 HamiltonianIR 流水线:声明是 observable_record,入口是本文件写进临时目录的平移不变小插件
(假 observer 的分析是坐标求和,过不了平移门;运行时仍用 manifest 的假入口,准入入口只用于准入)。
体系 = demo 驱动的 8 粒子键链,写成 System XML + PDB 给 HamiltonianIR 导入。
"""

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from molink.cli import main

ROOT = Path(__file__).resolve().parents[2]
FAKE_OBSERVER = ROOT / "molink" / "observer" / "manifests" / "fake_observer.yaml"
BASE = Path(tempfile.gettempdir()) / "molink_admission_tests"
FIELDS = ["e_coul_rl", "e_lj_rl", "g_pb_complex", "g_pb_receptor", "g_pb_ligand", "delta_g_pb",
          "sasa_complex", "sasa_receptor", "sasa_ligand", "delta_g_sa", "delta_g_mmpbsa",
          "iter_c", "iter_r", "iter_l", "converged", "sa_ok", "margin_A", "margin_lig_A"]

PLUGIN = '''
def build(config):
    def record(q, box, params, lam):
        out = {k: 1.0 for k in %r}
        out.update(iter_c=1, iter_r=1, iter_l=1, converged=True, sa_ok=True, flag=None)
        return out
    return record
''' % (FIELDS,)


def _hir():
    sys.path.insert(0, str(ROOT / "physics" / "hamiltonianir" / "src"))
    from hamiltonianir.hir.schema import PhysicalSystemDoc
    from hamiltonianir.importers.openmm_system import import_openmm_system
    from hamiltonianir.plugins import admit_plugin, parse_declaration, register, retire
    return PhysicalSystemDoc, import_openmm_system, admit_plugin, parse_declaration, register, retire


def _write_system(d: Path):
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    from molink.runtime.demo import build_observer_simulation
    sim = build_observer_simulation({}, {})
    (d / "system.xml").write_text(mm.XmlSerializer.serialize(sim.system))
    pos = sim.context.getState(getPositions=True).getPositions(asNumpy=True)
    with open(d / "system.pdb", "w") as fh:
        app.PDBFile.writeFile(sim.topology, pos, fh)
    return np.asarray(pos.value_in_unit(u.nanometer))


def _declaration(d: Path) -> Path:
    (d / "rec_plugin.py").write_text(PLUGIN)
    outs = []
    import yaml
    fields = yaml.safe_load(FAKE_OBSERVER.read_text())["outputs"]["records"]["fields"]
    for k in FIELDS:
        unit = str(fields[k])
        kind = {"1": "count", "bool": "flag"}.get(unit, "quantity")
        outs.append({"name": k, "kind": kind} | ({"unit": unit} if kind == "quantity" else {}))
    outs.append({"name": "flag", "kind": "text", "nullable": True})
    decl = {"schema_version": "0.2", "name": "fake_observer", "kind": "observable_record",
            "entry_point": f"{d / 'rec_plugin.py'}:build", "outputs": outs, "config": None}
    p = d / "declaration.json"
    p.write_text(json.dumps(decl))
    return p


class TestRunAdmission(unittest.TestCase):
    def setUp(self):
        self.d = BASE / self._testMethodName
        shutil.rmtree(self.d, ignore_errors=True)
        self.d.mkdir(parents=True)
        self.pos_nm = _write_system(self.d)
        self.decl_path = _declaration(self.d)
        self.registry = self.d / "registry"
        self.module_config = {"ref_extent": 14.0}

    def _instance(self, admission=True, config=None):
        inst = {"outputs": {"records": {"path": str(self.d / "records.csv")}},
                "module": {"config": dict(config or self.module_config)}}
        if admission:
            inst["admission"] = {"registry": str(self.registry), "declaration": str(self.decl_path),
                                 "system_xml": str(self.d / "system.xml"),
                                 "structure": str(self.d / "system.pdb")}
        p = self.d / "instance.json"
        p.write_text(json.dumps(inst))
        return p

    def _admit_and_register(self):
        PhysicalSystemDoc, imp, admit_plugin, parse_declaration, register, _ = _hir()
        d = json.loads(self.decl_path.read_text())
        d["config"] = self.module_config
        decl = parse_declaration(d)
        doc, _, _ = imp(self.d / "system.xml", self.d / "system.pdb")
        system = PhysicalSystemDoc.model_validate(doc)
        fields = {k: v for k, v in __import__("yaml").safe_load(FAKE_OBSERVER.read_text())
                  ["outputs"]["records"]["fields"].items()}
        report = admit_plugin(decl, system, self.pos_nm, {}, molink_fields=fields, runtime_columns=("flag",))
        self.assertEqual(report.verdict, "admitted", report.to_json())
        register(self.registry, decl, system, report)

    def _run(self, inst_path):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = main(["run", "--manifest", str(FAKE_OBSERVER), "--instance", str(inst_path),
                       "--total-steps", "1000", "--driver", "molink.runtime.demo:build_observer_simulation"])
        return rc, err.getvalue()

    def _meta(self):
        return json.load(open(self.d / "records.csv.meta.json"))

    def test_no_admission_block_runs_marked_not_admitted(self):
        rc, _ = self._run(self._instance(admission=False))
        self.assertEqual(rc, 0)
        self.assertEqual(self._meta()["admission"], {"status": "not_admitted"})

    def test_admitted_runs(self):
        self._admit_and_register()
        rc, err = self._run(self._instance())
        self.assertEqual(rc, 0, err)
        adm = self._meta()["admission"]
        self.assertEqual(adm["status"], "admitted")
        self.assertEqual(adm["plugin"], "fake_observer")

    def test_unregistered_refused(self):
        rc, err = self._run(self._instance())
        self.assertEqual(rc, 2)
        self.assertIn("HI-PLG-007", err)
        self.assertFalse((self.d / "records.csv").exists())

    def test_retired_refused(self):
        self._admit_and_register()
        _hir()[5](self.registry, "fake_observer", "no longer needed")
        rc, err = self._run(self._instance())
        self.assertEqual(rc, 2)
        self.assertIn("HI-PLG-008", err)
        self.assertIn("no longer needed", err)

    def test_config_change_refused_with_named_diff(self):
        self._admit_and_register()
        rc, err = self._run(self._instance(config={"ref_extent": 15.0}))
        self.assertEqual(rc, 2)
        self.assertIn("HI-PLG-007", err)
        self.assertIn("config.ref_extent: 14.0 != 15.0", err)


if __name__ == "__main__":
    unittest.main()
