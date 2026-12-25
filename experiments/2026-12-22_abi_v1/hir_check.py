"""HamiltonianIR 准入(H2)核对维里与每原子能量:f64 探针(rc 0.7 nm)放在 306 原子水盒上,策略 force_provider_gpu_v4 原样。
不登记(register=False),不碰现有登记。另跑一次不要这两个量的,报告里不应出现它们。"""
import json
import os
import sys

import yaml

from molink.forces.admission import admit

out = sys.argv[1]
D = "<repo>/experiments/2026-12-07_h2_force_admission"
decl = json.load(open(f"{D}/declaration.json"))
decl.update(name="abi_v1_probe", builder="hir_builder:build", energy_zero_note="analytic pair potential, zero at r >= rc")
json.dump(decl, open(f"{out}/declaration.json", "w"), indent=1)
man = yaml.safe_load(open("<repo>/molink/forces/manifests/module_graph.yaml"))
man["adapter"]["options"]["builder"] = "hir_builder:build"
yaml.safe_dump(man, open(f"{out}/manifest.yaml", "w"))
base = json.load(open(f"{D}/instance.json"))["admission"]
bad = 0
for quant, lib, ncomp in ((True, "f64", 6), (True, "ortho", 3), (False, "f64", None)):
    inst = {"modules": [{"library": os.environ["PROBE_DIR"] + f"/libmolink_abi_v1_probe_{lib}.so", "config": {"eps": 5.0, "rc": 0.7}}],
            "report_virial": quant, "report_atom_energies": quant,
            "admission": {**base, "registry": f"{out}/registry", "declaration": f"{out}/declaration.json"}}
    rep = admit(f"{out}/manifest.yaml", inst, register=False)
    json.dump(rep.to_json_dict(), open(f"{out}/report_{lib}_{quant}.json", "w"), indent=1)
    names = {f.check for f in rep.findings}
    want = {"virial_gradient_consistency", "virial_symmetry", "atom_energies_sum"}
    ok = rep.verdict == "admitted" and rep.measured.get("virial_components_checked") == ncomp and (want <= names if quant else not want & names)
    bad += not ok
    m = rep.measured
    print(f"  [{'PASS' if ok else 'FAIL'}] {lib} quantities {quant} ({ncomp} box components): {rep.verdict} {rep.tolerance_policy_id}, force residual {m.get('max_scaled_force_residual')}, "
          f"virial residual {m.get('virial_max_scaled_residual')}, asymmetry {m.get('virial_asymmetry')}, sum {m.get('atom_energies_sum_relative')}",
          [f"{f.check}: {f.message}" for f in rep.findings if f.status == "fail"])
print("ALL PASS" if not bad else "FAIL")
sys.exit(bool(bad))
