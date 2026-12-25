"""nsys 对照(2080 Ti,一个 shared_vec 模型,串行):跑 300 步,打印 getModuleTimings;nsys 的 sqlite 由 nsys_cmp.py 读。"""
import json, sys
sys.path.insert(0, "<repo>/experiments/2026-12-22_compose/d5")
from common import SE, context, spec, system  # noqa: E402
from molink import compose  # noqa: E402
from molink.forces import timings  # noqa: E402
s = system("big")
compose.attach(spec([f"{SE}/big/v_shared"], n=1, profiling=True), s)
c = context(s, "big")
c.getIntegrator().step(100)
c.getState(getEnergy=True)
timings.collect(c, reset=True)
c.getIntegrator().step(300)
c.getState(getEnergy=True)
t = timings.collect(c)
json.dump(t, open(sys.argv[1], "w"))
print(timings.text(t))
