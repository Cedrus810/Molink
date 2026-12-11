"""策略换版后重新准入并登记，再做一次运行前核对。用法：readmit.py <instance.json> <manifest.yaml>"""
import json
import sys

from molink.forces.admission import _load_manifest, admit, check_force_admission

inst, man = json.load(open(sys.argv[1])), sys.argv[2]
rep = admit(man, inst)
print("verdict", rep.verdict, rep.tolerance_policy_id, "fd residual", rep.measured.get("max_scaled_force_residual"),
      [f.check for f in rep.findings if f.status == "fail"], flush=True)
print("check", check_force_admission(_load_manifest(man), man, inst)["status"], flush=True)
