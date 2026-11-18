"""H1-3 验收(docs/PLAN_2026-11-18_H1_ADMISSION_LOOP.md):JAXPBSA 作为 observable_record 过 HamiltonianIR 准入。

- 声明:molink/observer/manifests/jaxpbsa_hir_declaration.json(手写,不从 manifest 派生;config 在这里填实例文件路径)。
- 体系:HamiltonianIR 语料里的 S4 溶质(tests/corpus/external/jaxpbsa_s4,1835 原子,真空;ADR-005)。
- 坐标:S4_dry.dcd 帧 0(同 probe.py / A2),Å → nm。
- 与 MOLINK manifest 一致性:molink_fields = jaxpbsa_observer.yaml 的 outputs.records.fields,runtime_columns = ("flag",)。
实例文件沿用 probe.py 写的 inst/(不存在就重写)。输出 out/admission_s4.json。
用法:openmm_dev/bin/python admit_s4.py
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HIR = ROOT / "physics" / "hamiltonianir"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HIR / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-15_jaxpbsa_observer_acceptance"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import a2_s4  # noqa: E402
from hamiltonianir.hir.schema import PhysicalSystemDoc  # noqa: E402
from hamiltonianir.importers.openmm_system import import_openmm_system  # noqa: E402
from hamiltonianir.plugins import admit_plugin, parse_declaration  # noqa: E402


def main():
    inst = HERE / "inst"
    if not (inst / "system.xml").exists():
        sysm, top, full_pos, solute_idx, lig, ref = a2_s4.system()
        config = a2_s4.write_files(sysm, top, full_pos, solute_idx, lig, ref, inst)
    else:
        config = {"system_xml": str(inst / "system.xml"), "topology_pdb": str(inst / "topology.pdb"),
                  "solute_idx": str(inst / "solute_idx.npy"),
                  "ligand_local_idx": str(inst / "ligand_local_idx.npy"),
                  "ref_coords": str(inst / "ref_coords.npy"), "analyzer_kwargs": dict(a2_s4.KW)}
    d = json.loads((ROOT / "molink/observer/manifests/jaxpbsa_hir_declaration.json").read_text())
    d["config"] = config
    decl = parse_declaration(d)

    s4 = HIR / "tests/corpus/external/jaxpbsa_s4"
    doc, _, _ = import_openmm_system(s4 / "S4_system.xml", s4 / "S4_complex.cif")
    system = PhysicalSystemDoc.model_validate(doc)
    pos_nm = a2_s4.frames()[0] / 10.0
    assert pos_nm.shape == (len(system.particles), 3), (pos_nm.shape, len(system.particles))

    manifest = yaml.safe_load((ROOT / "molink/observer/manifests/jaxpbsa_observer.yaml").read_text())
    fields = manifest["outputs"]["records"]["fields"]
    t0 = time.monotonic()
    report = admit_plugin(decl, system, pos_nm, {}, molink_fields=fields, runtime_columns=("flag",))
    dt = time.monotonic() - t0
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    (out / "admission_s4.json").write_text(report.to_json())
    print(f"verdict {report.verdict} (stage {report.stage_reached}) in {dt:.1f} s")
    for f in report.findings:
        print(f"  {f.stage:6s} {f.check:30s} {f.status:15s} {f.code or ''} {f.message[:120]}")
    print("translation max rel:", report.measured.get("translation_relative_shift"))


if __name__ == "__main__":
    main()
