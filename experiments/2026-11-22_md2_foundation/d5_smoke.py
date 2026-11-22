"""D5 冒烟(docs/PLAN_2026-11-22_MD2_FOUNDATION.md §2 D5),180:
A. 常数表完整(D4 冒烟在 180 上的标定,带空区域)、K = 32、备选给定 391 µs:应按模型选,不触发自跑;
B. 同一常数表去掉空区域标定(预测不完整):应触发自跑 benchmark,实测数和选择写进 decision 与 explain_lines;
C. 把 B 选中的计划(带 explain 段)写成模块计划文件,在 DHFR 的 OpenMM Context 里分别用新模块(build/kc_module-d5)
   和旧模块(build/kc_module-dev)建 MOLINKForce:新模块 create 时 stderr 打印说明;旧模块照常建立;两者能量相同。
   C 在子进程里跑(抓 C 层 stderr)。冒烟,不可续跑。用法:python d5_smoke.py <outdir> <d4 consts.json>
"""
import copy
import json
import os
import subprocess
import sys

sys.path.insert(0, "/home/ruigengji/molink/compiler")
sys.path.insert(0, "/home/ruigengji/molink/compiler/kernelcraft/tests")

ROOT = "/home/ruigengji/molink"


def part_ab(out, consts_path):
    from kernelcraft.backends.cuda import binding_table as bt
    from kernelcraft.runtime import force_region, region_bench
    from fusion.test_backend_choice import _spec
    lib = bt.load()
    consts = json.load(open(consts_path))
    res = {}
    for tag, cc in (("A_full", consts), ("B_no_region", {k: v for k, v in consts.items() if k != "region"})):
        region, dec = region_bench.decide(lib, _spec(32), cc, alternatives={"openmm_native": 391.0},
                                          module_overhead_us=4.4)
        res[tag] = dec
        print(f"[{tag}] mode {dec['mode']} chosen {dec['chosen']} trigger {dec['trigger']}")
        print(f"[{tag}] predicted {dec['predicted_us']}")
        if dec["measured_us"]:
            print(f"[{tag}] measured {dec['measured_us']} sources {dec['alternatives_source']}")
        print(f"[{tag}] decide {dec['decide_s']:.2f} s")
        if tag == "B_no_region" and region is not None:
            force_region.write_module_plan(region, os.path.join(out, "plan_B.txt"))
            print("[B] explain_lines:", region["explain_lines"])
    json.dump(res, open(os.path.join(out, "decisions.json"), "w"), indent=1, ensure_ascii=False)


CHILD = r'''
import json, sys
import numpy as np
import openmm as mm, openmm.app as app, openmm.unit as u, openmmtools, os
import molinkforce
plan, module = sys.argv[1], sys.argv[2]
loaded = mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
d = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
prm = app.AmberPrmtopFile(os.path.join(d, "JAC.prmtop")); crd = app.AmberInpcrdFile(os.path.join(d, "JAC.inpcrd"))
s = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
f = molinkforce.MOLINKForce("abi.module"); f.setModuleLibrary(module)
f.setModuleConfig(json.dumps({"plan_file": plan})); f.setForceGroup(1); s.addForce(f)
c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
c.setPeriodicBoxVectors(*crd.boxVectors); c.setPositions(crd.positions)
e = c.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
print("ENERGY %.12g" % e)
'''


def part_c(out):
    B = os.path.join(ROOT, "projects/openmm-kokkos/build/mb-20261120T163052")
    env = dict(os.environ, PYTHONPATH=f"{B}/cuda/python", OPENMM_KOKKOS_PLUGIN_DIR=f"{B}/cuda/plugins")
    plan = os.path.join(out, "plan_B.txt")
    res = {}
    for tag, mod in (("new_d5", "build/kc_module-d5"), ("old_dev", "build/kc_module-dev")):
        p = subprocess.run([sys.executable, "-c", CHILD, plan, os.path.join(ROOT, mod, "libkernelcraft_module.so")],
                           env=env, capture_output=True, text=True, timeout=600)
        open(os.path.join(out, f"C_{tag}.stderr"), "w").write(p.stderr)
        open(os.path.join(out, f"C_{tag}.stdout"), "w").write(p.stdout)
        printed = [l for l in p.stderr.splitlines() if l.startswith("[kernelcraft module]")]
        energy = next((float(l.split()[1]) for l in p.stdout.splitlines() if l.startswith("ENERGY")), None)
        res[tag] = {"rc": p.returncode, "printed": printed, "energy": energy}
        print(f"[C {tag}] rc {p.returncode} energy {energy} printed {len(printed)} lines")
        for l in printed:
            print("    " + l)
    ok = (res["new_d5"]["rc"] == 0 and res["old_dev"]["rc"] == 0 and len(res["new_d5"]["printed"]) > 0
          and len(res["old_dev"]["printed"]) == 0 and res["new_d5"]["energy"] == res["old_dev"]["energy"])
    print("C", "PASS" if ok else "FAIL")
    json.dump(res, open(os.path.join(out, "part_c.json"), "w"), indent=1, ensure_ascii=False)
    return ok


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    part_ab(out, sys.argv[2])
    sys.exit(0 if part_c(out) else 1)
