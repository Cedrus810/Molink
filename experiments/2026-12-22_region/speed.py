"""每步耗时。speed.py <mm|模型目录>:水里的丙氨酸二肽(2269 原子,PME,mixed,Verlet 0.5 fs);预热 1000 步,5 段取中位数。"""
import sys, time
import check as K
from check import mm, np, compose
a = sys.argv[1]; s = K.SYS()
if a != "mm":
    sp = K.SPEC(system_patches=K.PATCH); sp["components"][0]["instance"]["model_dir"] = f"{K.M}/{a}"; compose.attach(sp, s, log=lambda m: None)
c = K.ctx(s, K.X); c.setVelocitiesToTemperature(300, 7); it = c.getIntegrator(); n = 4000 if a == "mm" else 2000
sync = lambda: c.getState(getEnergy=True).getPotentialEnergy()  # noqa: E731
it.step(1000); sync(); r = []
for _ in range(5):
    t = time.perf_counter(); it.step(n); e = sync(); r.append((time.perf_counter() - t) / n * 1e3)
m = float(np.median(r)); print(f"{a}: {m:.4f} ms/step ({min(r):.4f}-{max(r):.4f}); {86400 / m * 1e3 * 0.5e-6:.0f} ns/day at 0.5 fs; E {e._value:.1f}", flush=True)
