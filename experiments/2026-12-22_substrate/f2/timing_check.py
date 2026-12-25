"""F2 / E5:分模块计时。用法:timing_check.py <steps> <out.json>;两个 pair_mlp 2448 原子,共享边向量。
1 关计时、开计时、旧插件无关(另跑)的每步耗时,交替 5 轮;2 不并发时 Σ模块 / 模块段 ≈ 1,每次评估的总时间不超过步时间;
3 并发时 overlap > 1;4 读数与 reset;5 没开计时时报错;开计时不改变力。"""
import json, os, statistics, sys, time
sys.path.insert(0, "<repo>/experiments/2026-12-22_compose/d5")
import numpy as np  # noqa: E402
import openmm as mm  # noqa: E402
from common import M, context, energy_forces, spec, system  # noqa: E402
from molink import compose  # noqa: E402
from molink.forces import timings  # noqa: E402

STEPS, OUT = int(sys.argv[1]), sys.argv[2]
dirs, fails = [f"{M}/big_{v}" for v in "xyv"], 0


def check(ok, what):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)


ctx = {}
for conc in (False, True):
    for prof in (False, True):
        s = system("big")
        compose.attach(spec(dirs, edge_sharing="vectors", concurrency=conc, profiling=prof), s)
        ctx[conc, prof] = context(s, "big")
f0, f1 = energy_forces(ctx[False, False]), energy_forces(ctx[False, True])
rel = float(np.abs(f0[1] - f1[1]).max() / np.abs(f0[1]).max())
check(rel < 1e-6 and abs(f0[0] - f1[0]) <= 1e-10 * abs(f0[0]), f"same forces with profiling: {rel:.1e}")
ms = {k: [] for k in ctx}
for r in range(6):
    for k, c in ctx.items():
        t0 = time.perf_counter()
        c.getIntegrator().step(STEPS)
        c.getState(getEnergy=True)
        if r:
            ms[k].append((time.perf_counter() - t0) / STEPS * 1e3)
        elif k[1]:
            timings.collect(c, reset=True)   # 预热那一轮不算
med = {k: statistics.median(v) for k, v in ms.items()}
half = {k: (max(v) - min(v)) / 2 for k, v in ms.items()}
for conc in (False, True):
    a, b = med[conc, False], med[conc, True]
    print(f"       concurrent={conc}: off {a:.4f} +-{half[conc, False]:.4f}, on {b:.4f} +-{half[conc, True]:.4f} ms/step ({100 * (b / a - 1):+.1f}%)")
res = {}
for conc in (False, True):
    (t,) = timings.collect(ctx[conc, True])
    res[str(conc)] = t
    print(timings.text([t]), f"\n  before {t['before_modules_us']['mean']:.1f}, after {t['after_modules_us']['mean']:.1f} us, skipped {t['skipped']}", flush=True)
    check(t["total_us"]["mean"] / 1e3 <= med[conc, True] * 1.02, f"force evaluation {t['total_us']['mean'] / 1e3:.4f} ms within the step {med[conc, True]:.4f} ms")
    check(abs(t["overlap"] - 1) < 0.05 if not conc else t["overlap"] > 1.05, f"overlap {t['overlap']:.3f} with concurrent={conc}")
timings.collect(ctx[True, True], reset=True)
check(timings.collect(ctx[True, True])[0]["samples"] == 0, "reset")
check(timings.collect(ctx[True, False]) == [], "not collected when off")
import molinkforce  # noqa: E402
f = next(molinkforce.MOLINKForce.cast(g) for g in ctx[True, False].getSystem().getForces() if molinkforce.MOLINKForce.isinstance(g))
try:
    f.getModuleTimings(ctx[True, False])
    check(False, "getModuleTimings without setProfiling")
except Exception as e:  # noqa: BLE001
    check("setProfiling(true)" in str(e), f"off: {e}")
json.dump({"ms": {str(k): v for k, v in ms.items()}, "timings": res}, open(OUT, "w"), indent=1)
print("timing:", "ALL PASS" if not fails else f"{fails} FAIL")
sys.exit(bool(fails))
