"""W1:不用权重时的力、能量、轨迹、XML,供新旧构建逐位比较。dump.py <out.npz>"""
import sys
from common import *  # noqa: F401,F403
from molink.compose import graph
out = {}
def run(name, inst, base, x):  # noqa: E302
    c, _f = make(inst, base, x)
    e, F = energy_forces(c)
    c.getIntegrator().step(200)
    out[f"{name}/E"], out[f"{name}/F"] = e, F
    out[f"{name}/x"] = np.asarray(c.getState(getPositions=True).getPositions(asNumpy=True)._value)
mix = [probe("f32", 5.0), probe("f64", 3.0), probe("fixed64", 4.0)]
run("one", {"modules": mix[:1]}, box200, X)
run("two_f32", {"modules": [probe("f32", 5.0), probe("f32", 2.0)]}, box200, X)
run("mix", {"modules": mix}, box200, X)
run("mix_conc", {"modules": mix, "concurrent_modules": True}, box200, X)
run("mix_async", {"modules": mix, "async_execution": True}, box200, X)
for sh in graph.SHARING:
    run(f"jax_{sh}", graph.build(models(water("cubic")), sh, False, LIBS, {"report_virial": True}), lambda: water("cubic"), config("cubic")[2])
s = box200(); attach(s, MF, {"force_group": 1, "modules": mix})
out["xml"] = mm.XmlSerializer.serialize(s)
np.savez(sys.argv[1], **out); print("dumped", len(out))
