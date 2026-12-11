"""H2 首例（pair_mlp，ADR-008 §6）的输入：MD 侧 System（306 个 O/H 粒子 + 盒子，不含力）、结构 pdb、声明、实例。
用法：prep.py <outdir>。体系取 OpenMMML-DPA4C phaseA cfg.npz 的 cubic（与 2026-11-25_jaxmlp_base 的 pair_cubic 导出一致）。"""
import json
import os
import sys

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

OUT = os.path.abspath(sys.argv[1])
ROOT = "/home/ruigengji/molink"
c = np.load("/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
sym, pos, box = [str(s) for s in c["cubic/sym"]], np.asarray(c["cubic/pos"], float), np.asarray(c["cubic/box"], float)
s = mm.System()
for x in sym:
    s.addParticle({"H": 1.008, "O": 15.999}[x])
s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
open(os.path.join(OUT, "md_system.xml"), "w").write(mm.XmlSerializer.serialize(s))
top = app.Topology()
ch = top.addChain()
for k in range(0, len(sym), 3):
    r = top.addResidue("HOH", ch)
    for name, el in zip(("O", "H1", "H2"), sym[k:k + 3]):
        top.addAtom(name, app.element.get_by_symbol(el), r)
top.setPeriodicBoxVectors([mm.Vec3(*v) for v in box] * u.nanometer)
with open(os.path.join(OUT, "md.pdb"), "w") as fh:
    app.PDBFile.writeFile(top, pos * 10.0 * u.angstrom, fh)

decl = {"schema_version": "0.3", "name": "pair_mlp_cubic", "kind": "force_provider",
        "entry_point": "molink.forces.admission:evaluator", "builder": "molink.forces.entries.jax_mlp:build",
        "energy_unit": "kJ/mol", "force_unit": "kJ/mol/nm", "position_unit": "nm", "periodic": True,
        "precision": "mixed", "role_in_hamiltonian": "dynamics", "energy_channel": "custom",
        "energy_zero": "interaction_only",
        "energy_zero_note": "pair_mlp: sum over pairs, every pair term vanishes at r >= 0.5 nm (no atomic reference "
                            "energies); jax_mlp ABI: positions and forces float32, energy float64"}
json.dump(decl, open(os.path.join(OUT, "declaration.json"), "w"), indent=1)
ENV = "/home/ruigengji/miniforge3/envs/openmm_dev"
inst = {"model_dir": f"{ROOT}/experiments/2026-11-25_jaxmlp_base/pair_cubic", "periodic": True,
        "module": f"{ROOT}/experiments/2026-12-03_cueq_probe/b2_5/build/libmolink_jax_mlp.so",
        "pjrt_plugin": f"{ENV}/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so",
        "admission": {"registry": os.path.join(OUT, "registry"), "declaration": os.path.join(OUT, "declaration.json"),
                      "system_xml": os.path.join(OUT, "md_system.xml"), "structure": os.path.join(OUT, "md.pdb"),
                      "evaluate_on": {"platform": "CUDA", "properties": {"Precision": "mixed"}}}}
json.dump(inst, open(os.path.join(OUT, "instance.json"), "w"), indent=1)
print("wrote", OUT)
