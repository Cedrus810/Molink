"""H2 首例：pair_mlp 准入 + 登记，然后 `molink run` 带准入核对跑 200 步；改实例（pjrt_plugin 换成另一份文件）后拒跑。
用法：admit_run.py <instance.json> <manifest.yaml>"""
import json
import os
import sys

from molink.cli import main
from molink.forces.admission import admit

inst_path, manifest = sys.argv[1:3]
inst = json.load(open(inst_path))
rep = admit(manifest, inst)
open("admission_report.json", "w").write(rep.to_json())
print("verdict", rep.verdict, "policy", rep.tolerance_policy_id, json.dumps(rep.measured), flush=True)
for f in rep.findings:
    print(f"  {f.stage:6s} {f.check:32s} {f.status}", f.message, flush=True)
argv = ["run", "--manifest", manifest, "--driver", "driver:build", "--total-steps", "200"]
rc = main(argv + ["--instance", inst_path, "--out", "run_admitted"])
print("run admitted: rc", rc, json.load(open("run_admitted/run.json"))["admission"] if rc == 0 else "", flush=True)
bad = {**inst, "pjrt_plugin": "/home/ruigengji/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages/"
                              "jax_plugins/xla_cuda12/xla_cuda_plugin.so"}
json.dump(bad, open("instance_changed.json", "w"), indent=1)
rc = main(argv + ["--instance", "instance_changed.json", "--out", "run_changed"])
print("run changed: rc", rc, flush=True)
