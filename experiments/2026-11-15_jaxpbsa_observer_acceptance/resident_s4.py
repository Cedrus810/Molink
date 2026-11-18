"""resident 在真实体系 S4 上的效果:同一 Python 进程里先后两个 ObserverReporter(同一生产配置:pilot 1000 帧),
各处理 S4_dry 第 0 帧;比较第二个 reporter 的构建墙钟,并核对两次结果逐位相同。per_run 与 resident 各一轮(各自新进程)。
用法:A2_CFG=prod <python> resident_s4.py <per_run|resident> <out.json>
"""
import copy
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a2_s4 as A  # noqa: E402  复用体系构建 / 帧 / 实例写法(CFG=prod)

from molink_poc.jaxpbsa_entry import write_instance_files  # noqa: E402
from molink_poc.manifest_check import load_manifest  # noqa: E402
from molink_poc.runtime import ObserverReporter, shutdown_resident_workers  # noqa: E402

mode, out = sys.argv[1], sys.argv[2]
sysm, top, pos, idx, lig, ref = A.system()
frame = A.frames()[0]
cfg = write_instance_files(sysm, top, idx, lig, ref, Path(out).parent / f"resident_files_{mode}",
                           analyzer_kwargs=A.kwargs())
man = copy.deepcopy(load_manifest(A.POC / "manifests/jaxpbsa_observer.yaml"))
man["startup"] = {"reuse": mode}
rows = []
for k in range(2):
    inst = {"interval_steps": 25000, "max_pending": 2, "on_backlog": "error", "on_violation": "flag",
            "atoms": {"indices": [int(i) for i in idx]},
            "outputs": {"records": {"path": str(Path(out).parent / f"resident_{mode}_{k}.csv")}},
            "module": {"config": cfg}}
    t0 = time.perf_counter()
    rep = ObserverReporter(man, instance=inst, close_timeout=3600)
    build = time.perf_counter() - t0
    rep.report(SimpleNamespace(currentStep=25000), A.State(frame, 0.0))
    rep.close(timeout=3600)
    rows.append({"k": k, "build_s": build, "pid": rep.worker_pid, "from_pool": rep.worker_from_pool,
                 "analyzer_reused": rep.worker_reused, "builds": rep.worker_builds,
                 "result": {f: rep.latest_result[f] for f in A.FIELDS}})
shutdown_resident_workers()
same = rows[0]["result"] == rows[1]["result"]
Path(out).write_text(json.dumps({"mode": mode, "runs": rows, "results_identical": same}, indent=1) + "\n")
for r in rows:
    print(mode, r["k"], f"build {r['build_s']:.2f}s pid {r['pid']} from_pool {r['from_pool']} "
          f"reused {r['analyzer_reused']} builds {r['builds']}", flush=True)
print(mode, "results_identical", same, flush=True)
