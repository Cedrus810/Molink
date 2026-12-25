"""`molink run` 端到端:两个 pair 模型 + KERNELCRAFT 区域(cse auto)+ schedule;60 步中断后续跑到 120。判据:每行动能逐字相同(轨迹逐位一致);势能
相对差 ≤ 边数·ε64(GPU 上能量求和次序不定,两次连续跑之间也有末位差)。"""
import json, os, shutil, sys
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
from common import M, spec  # noqa: E402
from molink import compose  # noqa: E402
from molink.cli import main  # noqa: E402

W = os.path.join(H, "out", "run")
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)
grp = {"indices": list(range(0, 60, 3))}
sp = spec([f"{M}/pair_{v}" for v in "xyv"], cache_dir=os.path.join(H, "out", "cache_run"))
sp["components"].append({"id": "bias", "manifest": "kernelcraft_region", "instance": {"base_dir": W, "force_group": 2, "cse": "auto", "operators": [
    {"name": "rg", "type": "cv_bias", "params": {"kind": "gyration", "atoms": grp, "func": "harmonic", "k": 50.0, "at": 0.6}},
    {"name": "rw", "type": "cv_bias", "params": {"kind": "gyration", "atoms": grp, "func": "upper_wall", "k": 80.0, "at": 0.5}},
    {"name": "d", "type": "cv_bias", "params": {"kind": "distance", "atoms": {"indices": [0, 30]}, "func": "harmonic", "k": 100.0, "at": 0.5}}]}})
sp["schedule"] = {"report": 10, "update": 30, "save": 20}
json.dump(sp, open(f"{W}/spec.json", "w"), indent=1)
argv = ["run", "--manifest", os.path.join(compose.MANIFESTS, "compose.yaml"), "--instance", f"{W}/spec.json", "--driver", "common:driver"]
rc = [main(argv + ["--total-steps", "120", "--out", f"{W}/a"]), main(argv + ["--total-steps", "60", "--out", f"{W}/b"]), main(argv + ["--total-steps", "120", "--out", f"{W}/b"])]
a, b = (open(f"{W}/{k}/energies.csv").read() for k in "ab")
ra, rb = ([r.split(",") for r in t.strip().splitlines()[1:]] for t in (a, b))
kin = [r[3] for r in ra] == [r[3] for r in rb]
dE = max(abs(float(x[2]) - float(y[2])) / abs(float(x[2])) for x, y in zip(ra, rb))
ok = rc == [0, 0, 0] and len(ra) == len(rb) == 12 and kin and dE <= 7113 * 2.2e-16
print(open(f"{W}/kernelcraft_region.plan.txt").read().split("\nexplain ")[-1])
print(a.splitlines()[-1])
print("molink run:", "PASS" if ok else f"FAIL rc={rc} kinetic same={kin}")
print(f"kinetic energies identical: {kin}; largest relative potential difference {dE:.1e}")
sys.exit(not ok)
