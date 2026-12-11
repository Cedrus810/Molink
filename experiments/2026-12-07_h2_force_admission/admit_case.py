"""ADR-008 准入一个模块并跑：（可选）先做一次运行前核对并记录结果 → admit + 登记 → `molink run` 带准入核对 200 步
→ 改实例（一个键）后再跑，应拒跑。
用法：admit_case.py <tag> <instance.json> <manifest.yaml> <改的键> <新值 JSON> [--precheck]"""
import json
import sys

from molink.cli import main
from molink.forces.admission import AdmissionRefused, admit, check_force_admission, _load_manifest

tag, inst_path, manifest, key, newval = sys.argv[1:6]
inst = json.load(open(inst_path))
if "--precheck" in sys.argv:
    try:
        print("precheck:", check_force_admission(_load_manifest(manifest), manifest, inst), flush=True)
    except AdmissionRefused as e:
        print("precheck refused:", e, flush=True)
rep = admit(manifest, inst)
open(f"admission_report_{tag}.json", "w").write(rep.to_json())
print("verdict", rep.verdict, "policy", rep.tolerance_policy_id, json.dumps(rep.measured), flush=True)
for f in rep.findings:
    print(f"  {f.stage:6s} {f.check:32s} {f.status}", f.message, flush=True)
argv = ["run", "--manifest", manifest, "--driver", "driver:build", "--total-steps", "200"]
rc = main(argv + ["--instance", inst_path, "--out", f"run_admitted_{tag}"])
print("run admitted: rc", rc, json.load(open(f"run_admitted_{tag}/run.json"))["admission"] if rc == 0 else "", flush=True)
bad = {**inst, key: json.loads(newval)}
json.dump(bad, open(f"instance_changed_{tag}.json", "w"), indent=1)
rc = main(argv + ["--instance", f"instance_changed_{tag}.json", "--out", f"run_changed_{tag}"])
print("run changed: rc", rc, flush=True)
