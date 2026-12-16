"""jax_mlp 溢出检查按 Context 作用域(2026-12-16):同一进程两个 Context,都用新库 build/jax_mlp-20261216。
A = 容量过小的导出(12-08 pair_cap20000),B = 正常的 pair_cubic(12-07 准入用的模型);体系同 12-07(306 原子水盒)。
各走 20 步:A 的力评估报溢出、A 作用域的提交前检查报错;B 照常,B 作用域的检查通过。用法:python check_jax_scope.py
(cwd = experiments/2026-12-07_h2_force_admission,环境 env.sh)"""
import json
import sys

import openmm as mm
import openmm.unit as u

from molink.forces import attach
from molink.runtime import commit_checks
import driver  # 12-07 的 driver

LIB = "/home/ruigengji/molink/build/jax_mlp-20261216/libmolink_jax_mlp.so"
MAN = "/home/ruigengji/molink/molink/forces/manifests/jax_mlp.yaml"
import yaml  # noqa: E402
man = yaml.safe_load(open(MAN))
base = json.load(open("instance.json"))
cap = json.load(open("/home/ruigengji/molink/experiments/2026-12-08_jax_overflow/instance_cap20000.json"))
ctxs = {}
for name, model in (("A", cap["model_dir"]), ("B", base["model_dir"])):
    inst = {k: v for k, v in base.items() if k != "admission"}
    inst.update(model_dir=model, module=LIB, force_group=1)
    b = driver.build(man, inst)
    attach(b["system"], man, inst, validate=False, check_admission=False)
    c = mm.Context(b["system"], b["integrator"], mm.Platform.getPlatformByName(b.get("platform", "CUDA")),
                   dict(b.get("properties") or {}))
    c.setPositions(b["positions"] * u.nanometer)
    ctxs[name] = c
ok = True
res = {}
for name, c in ctxs.items():
    try:
        for _ in range(4):
            c.getIntegrator().step(5)
            c.getState(getEnergy=True)
        step = "ok"
    except Exception as e:  # noqa: BLE001
        step = f"raised {str(e)[:120]}"
    try:
        commit_checks.run(commit_checks.scopes_of(c))
        chk = "ok"
    except Exception as e:  # noqa: BLE001
        chk = f"raised {str(e)[:120]}"
    res[name] = (step, chk, sorted(commit_checks.scopes_of(c) or []))
    print(name, "steps:", step, "| own checks:", chk, "| scopes", res[name][2], flush=True)
ok = res["A"][0].startswith("raised") and res["A"][1].startswith("raised") and res["B"] [:2] == ("ok", "ok")
print("check_jax_scope", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
