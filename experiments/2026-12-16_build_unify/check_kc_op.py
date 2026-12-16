"""KERNELCRAFT 模块 create 时核对计划 op 码(2026-12-16):把入口实验计划里一个发射的 op 改成 99,建 Context 应在 create
时报 "does not know";正常计划照常。用法:python check_kc_op.py OUT MODULE_SO"""
import json
import os
import sys

import openmm as mm
import openmm.unit as u

sys.path.insert(0, "/home/ruigengji/molink/compiler")
sys.path.insert(0, "/home/ruigengji/molink/experiments/2026-12-16_kc_molink_entry")
import driver  # noqa: E402
from kernelcraft.runtime import force_region  # noqa: E402
from molink.forces.entries import kernelcraft_region as kr  # noqa: E402

out, mod = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
inst = json.load(open("/home/ruigengji/molink/experiments/2026-12-16_kc_molink_entry/instance.json"))
inst.update(module=mod, plan_file=os.path.join(out, "plan.txt"))
ok = True
for case in ("good", "op99"):
    b = driver.build({}, {})
    region, plan, _ = kr.export_region(inst, b["system"])
    if case == "op99":
        region["launches"][1]["op"] = 99
        force_region.write_module_plan(region, plan)
    from molink.jaxmlp.force import _load_plugins
    _load_plugins()
    import molinkforce
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(mod)
    f.setModuleConfig(json.dumps({"plan_file": plan}))
    for g in region["globals"]:
        f.addGlobalParameter(g, 1.5)
    for name in sorted(region.get("tables") or {}, key=lambda k: region["tables"][k]["slot"]):
        f.addTable(name, [region["tables"][name]["count"]])
    b["system"].addForce(f)
    try:
        ctx = mm.Context(b["system"], b["integrator"], mm.Platform.getPlatformByName("CUDA"))
        ctx.setPositions(b["positions"] * u.nanometer)
        e = ctx.getState(getEnergy=True).getPotentialEnergy()
        msg = f"ok, E {e}"
        good = case == "good"
    except Exception as ex:  # noqa: BLE001
        msg = str(ex)
        good = case == "op99" and "does not know" in msg
    ok &= good
    print(f"{case}: {msg[:300]}  {'PASS' if good else 'FAIL'}", flush=True)
print("check_kc_op", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
