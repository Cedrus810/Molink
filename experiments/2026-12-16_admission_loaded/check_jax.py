"""P1.4(2026-12-16):jax_mlp 侧。用法:python check_jax.py OUT(环境 = experiments/2026-12-07_h2_force_admission/env.sh,
cwd 在那个目录,driver:build 用它的 driver.py)。
A. 12-07 登记的 pair_mlp 实例(模块库是 12-03 编的,没有容量溢出检查):按 v4 重新准入(这次报告里带 loaded),
   molink run 200 步 → 应提示缺 molink_jax_mlp_check_overflow;run.json 的 loaded 记库与导出;与准入时记录无差。
B. 同一实例只把 module 换成 12-08 起编的库(有溢出检查):登记的 blocking 字段(config.module 的 path + size)变了 → 拒跑。
C. 容量过小的导出(12-08 的 pair_cap20000,12-08 的库)按同一声明准入(临时登记目录)→ 应在 oracle 求值时报溢出、拒绝。"""
import copy
import json
import os
import sys

from molink.cli import main
from molink.forces.admission import admit

OUT = sys.argv[1]
H2 = "/home/ruigengji/molink/experiments/2026-12-07_h2_force_admission"
MAN = "/home/ruigengji/molink/molink/forces/manifests/jax_mlp.yaml"
NEWLIB = "/home/ruigengji/molink/experiments/2026-12-08_jax_overflow/build/libmolink_jax_mlp.so"
os.makedirs(OUT, exist_ok=True)
res = {}
inst = json.load(open(os.path.join(H2, "instance.json")))
rep = admit(MAN, inst)
print("A admit", rep.verdict, rep.tolerance_policy_id, "loaded recorded:", "loaded" in rep.measured, flush=True)
argv = ["run", "--manifest", MAN, "--driver", "driver:build", "--total-steps", "200"]
rc = main(argv + ["--instance", os.path.join(H2, "instance.json"), "--out", os.path.join(OUT, "A_run")])
meta = json.load(open(os.path.join(OUT, "A_run", "run.json")))
mods = [m for f in meta["loaded"]["forces"] for m in f["modules"]]
print("A run rc", rc, "device", meta["loaded"]["properties"].get("DeviceName"), "modules",
      [(m["library"], m.get("exports", {}).get("molink_jax_mlp_check_overflow")) for m in mods],
      "diff vs admission", meta.get("loaded_diff_vs_admission"), flush=True)
res["A"] = {"admit": rep.verdict, "rc": rc, "loaded": meta["loaded"], "diff": meta.get("loaded_diff_vs_admission")}
ib = copy.deepcopy(inst)
ib["module"] = NEWLIB
pb = os.path.join(OUT, "instance_newlib.json")
json.dump(ib, open(pb, "w"), indent=1)
rc = main(argv + ["--instance", pb, "--out", os.path.join(OUT, "B_run")])
print("B run with another module build: rc", rc, flush=True)
res["B"] = {"rc": rc}
ic = json.load(open("/home/ruigengji/molink/experiments/2026-12-08_jax_overflow/instance_cap20000.json"))
ic["admission"] = dict(inst["admission"], registry=os.path.join(OUT, "registry_tmp"))
rep = admit(MAN, ic, register=True)
fails = [(f.check, f.code, f.message[:160]) for f in rep.findings if f.status == "fail"]
print("C admit cap20000:", rep.verdict, fails, flush=True)
res["C"] = {"verdict": rep.verdict, "fails": fails}
ok = res["A"]["admit"] == "admitted" and res["A"]["rc"] == 0 and res["B"]["rc"] == 2 and res["C"]["verdict"] == "rejected"
json.dump({"ok": ok, **res}, open(os.path.join(OUT, "check_jax.json"), "w"), indent=1, default=str)
print("check_jax", "PASS" if ok else "FAIL")
