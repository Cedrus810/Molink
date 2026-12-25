"""每步耗时:两个 pair_mlp(306 原子,共享边向量)。timing.py <plain|weighted|full>;full = 权重 + 统计,另测 observe() 与分模块计时。"""
import sys, time
from common import *  # noqa: F401,F403
from molink.compose import graph
k = sys.argv[1]
g = graph.build(models(water("cubic"), (0.5, 0.5) if k != "plain" else (None, None)), "vectors", False, LIBS, statistics="models" if k == "full" else None)
c, f = make(g, lambda: water("cubic"), config("cubic")[2]); it = c.getIntegrator(); it.step(500); energy_forces(c)
def t(fn, n):  # noqa: E302
    r = []
    for _ in range(5):
        a = time.perf_counter(); fn(n); energy_forces(c); r.append((time.perf_counter() - a) / n * 1e3)
    return f"{np.median(r):.4f} ({min(r):.4f}-{max(r):.4f}) ms"
print(k, "per step", t(it.step, 2000))
if k == "full":
    from molink.forces import hamiltonian
    print(k, "observe() with readback", t(lambda n: [hamiltonian.observe(c) for _ in range(n)], 200))
    c, f = make({**g, "profiling": True}, lambda: water("cubic"), config("cubic")[2]); c.getIntegrator().step(200); f.observe(c)
    import json
    j = json.loads(f.getModuleTimings(c)); print(k, "profiling", j["samples"], [m["time_us"]["median"] for m in j["modules"]])
