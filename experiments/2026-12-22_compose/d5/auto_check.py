"""C3:auto 选的 vs 人工全扫(6 种组合各一个 Context,交替 5 轮),力对照 CPU 参照。用法:auto_check.py <big|dpa4> <steps> <out.json>"""
import json, os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from common import M, SE, config, context, energy_forces, spec, system  # noqa: E402
from molink import compose  # noqa: E402

CASE, STEPS, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
name = "big" if CASE == "big" else "cubic"
dirs = [f"{M}/{CASE}_{v}" for v in "xyv"]
ref = np.load(f"{SE}/big/x_compact/cpu_ref_big.npz" if CASE == "big" else f"{M}/dpa4_x/cpu_ref_cubic.npz")
_sym, box, pos, _rc = config(name)
cache = os.path.join(os.path.dirname(OUT), f"cache_{CASE}")
s = system(name)
t0 = time.perf_counter()
plan = compose.attach(spec(dirs, cache_dir=cache), s, positions=pos, box=box)
t_auto = time.perf_counter() - t0
print(compose.plan_text(plan), f"\nauto took {t_auto:.1f} s", flush=True)
g = plan["model_groups"][0]
chosen = (g["sharing"], g["concurrent"])
E, F = energy_forces(context(s, name))
rel = lambda a, b: float(np.abs(a - b).max() / np.abs(b).max())  # noqa: E731
t0 = time.perf_counter()
p2 = compose.attach(spec(dirs, cache_dir=cache), system(name))
cached = p2["model_groups"][0]
ok_cache = cached["source"].startswith("cache ") and (cached["sharing"], cached["concurrent"]) == chosen
print(f"second build: {cached['source']} in {time.perf_counter() - t0:.2f} s", flush=True)
ctxs = {}
for sh in ("none", "edges", "vectors"):
    for c in (False, True):
        s1 = system(name)
        compose.attach(spec(dirs, edge_sharing=sh, concurrency=c), s1)
        ctxs[sh, c] = context(s1, name)
En, Fn = energy_forces(ctxs["none", False])
lim = 2 * rel(Fn, 2 * ref["F"])
ok_f = rel(F, Fn) <= lim and abs(E - En) / abs(En) <= 1e-6
print(f"forces of the chosen plan vs separate edge lists: {rel(F, Fn):.2e} (limit {lim:.2e} = 2 x difference to the CPU reference), energy {abs(E - En) / abs(En):.1e}", flush=True)
ms = {k: [] for k in ctxs}
for r in range(6):
    for k, c in ctxs.items():
        t0 = time.perf_counter()
        c.getIntegrator().step(STEPS)
        c.getState(getEnergy=True)
        if r:
            ms[k].append((time.perf_counter() - t0) / STEPS * 1e3)
med = {k: statistics.median(v) for k, v in ms.items()}
half = {k: (max(v) - min(v)) / 2 for k, v in ms.items()}
best = min(med, key=med.get)
for k in sorted(med, key=med.get):
    print(f"  {compose.decide.key_name(*k):20s} {med[k]:.4f} ms/step  +-{half[k]:.4f}" + ("  <- auto" if k == chosen else ""))
ok_best = med[chosen] - med[best] <= half[chosen] + half[best]
print(f"manual best {compose.decide.key_name(*best)}; auto {compose.decide.key_name(*chosen)}: " + ("same" if best == chosen else f"{100 * (med[chosen] / med[best] - 1):.1f}% slower"))
json.dump({"plan": plan, "auto_seconds": t_auto, "manual_ms": {compose.decide.key_name(*k): v for k, v in ms.items()}, "force_rel": rel(F, Fn), "limit": lim}, open(OUT, "w"), indent=1, default=str)
print(CASE, "PASS" if ok_cache and ok_f and ok_best else f"FAIL cache={ok_cache} force={ok_f} best={ok_best}")
sys.exit(not (ok_cache and ok_f and ok_best))
