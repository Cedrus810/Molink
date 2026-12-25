"""关着计时的每步耗时(新旧插件各起进程交替跑):base.py → 一行 JSON。体系同 timing_check.py。"""
import json, statistics, sys, time
sys.path.insert(0, "<repo>/experiments/2026-12-22_compose/d5")
from common import M, context, spec, system  # noqa: E402
from molink import compose  # noqa: E402
out = {}
for conc in (False, True):
    s = system("big")
    compose.attach(spec([f"{M}/big_{v}" for v in "xyv"], edge_sharing="vectors", concurrency=conc), s)
    c = context(s, "big")
    v = []
    for r in range(6):
        t0 = time.perf_counter()
        c.getIntegrator().step(500)
        c.getState(getEnergy=True)
        v.append((time.perf_counter() - t0) / 500 * 1e3)
    out["concurrent" if conc else "serial"] = statistics.median(v[1:])
    del c
print(json.dumps(out))
