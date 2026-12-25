"""molink run + 出错的模块:不提交出错那一段。探针(不在 module_graph 的旧符号名单里)从第 170 次力评估起 check_status 报错。"""
import json
import os
import subprocess
import sys

H, out = os.path.dirname(os.path.abspath(__file__)), sys.argv[1]
os.environ["PYTHONPATH"] += ":" + H
bad = 0
for name, cfg, want in (("good", {}, 0), ("failing", {"fail_at": 170}, 1)):
    inst = os.path.join(out, name + ".json")
    json.dump({"modules": [{"library": os.environ["PROBE_DIR"] + "/libmolink_abi_v1_probe_fixed64.so",
                            "config": {"eps": 5.0, "rc": 1.0, **cfg}}]}, open(inst, "w"))
    r = subprocess.run([sys.executable, "-m", "molink.cli", "run", "--manifest", "<repo>/molink/forces/manifests/module_graph.yaml",
                        "--instance", inst, "--driver", "probe_driver:build", "--out", f"{out}/{name}", "--total-steps", "300"],
                       capture_output=True, text=True)
    step = json.load(open(f"{out}/{name}/state.json"))["step"]
    rows = [int(t.split(",")[0]) for t in open(f"{out}/{name}/energies.csv").read().split("\n")[1:] if t]
    ok = r.returncode == want and rows[-1] == step and (step == 300 if want == 0 else step in (100, 150))
    bad += not ok
    msg = [t for t in (r.stdout + r.stderr).splitlines() if "injected" in t][:1]
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: rc {r.returncode}, state.json step {step}, last energies row {rows[-1]} {msg}")
print("ALL PASS" if not bad else "FAIL")
sys.exit(bool(bad))
