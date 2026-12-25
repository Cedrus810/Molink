"""MixedBatch 的 GPU 验收与耗时:MACE-OFF 上 6 个组成不同的体系(丙氨酸二肽、二肽 + 水、纯水簇,22–60 原子)× 32 帧。
对照:每个体系单独一个 BatchModel 式的求值(K = 1 的同一段代码)与 BatchModel(二肽,走导出函数的代码)。"""
import json, time  # noqa: E401
import numpy as np, openmm as mm  # noqa: E401
from molink.jaxmlp.batch import BatchModel, MixedBatch
M, fails = "<repo>/experiments/2026-12-22_region/models", 0


def check(ok, what):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)


D = f"{M}/mace_alone_sm_75"; meta = json.load(open(f"{D}/meta.json")); pep = json.load(open(f"{M}/region.json"))["atoms"]
x, box = np.load(f"{M}/pos.npy"), np.load(f"{M}/box.npy"); s = mm.XmlSerializer.deserialize(open(f"{M}/system.xml").read())
inside = set(pep); O = [i for i in range(len(x)) if i not in inside and 15 < s.getParticleMass(i)._value < 17 and i + 2 < len(x) and s.getParticleMass(i + 1)._value < 5]
near = sorted(O, key=lambda i: np.linalg.norm(x[i] - x[pep].mean(0)))
water = lambda n, a=0: [j for i in near[a:a + n] for j in (i, i + 1, i + 2)]  # noqa: E731
sets = [pep, pep + water(2), pep + water(6), water(8), water(12, 5), water(20, 9)]
sym = lambda a: [meta["symbols"].split(",")[pep.index(i)] if i in inside else ("O" if s.getParticleMass(i)._value > 5 else "H") for i in a]  # noqa: E731
T, rng = 32, np.random.default_rng(1)
P = [np.array([x[a] + rng.normal(0, 0.003, (len(a), 3)) for _ in range(T)]) for a in sets]; H = [np.broadcast_to(box * k, (T, 3, 3)) for k in (1, 1.0, 1.1, 1.2, 1.0, 1.3)]
want = ("energy", "forces"); S = [sym(a) for a in sets]
ones = [MixedBatch(D, [q], 1) for q in S]; [o.evaluate([p], [h], want) for o, p, h in zip(ones, P, H)]   # 编译
t = time.perf_counter(); ref = [o.evaluate([p], [h], want) for o, p, h in zip(ones, P, H)]; t1 = time.perf_counter() - t
E = np.concatenate([r["energy"] for r in ref], axis=1); fmax = max(np.abs(r["forces"][0]).max() for r in ref)
one = BatchModel(D, 8).evaluate(P[0], H[0], want=want)
tol = 1e-6 * np.abs(E).max()
check(np.abs(one["energy"] - E[:, 0]).max() <= tol and np.abs(one["forces"] - ref[0]["forces"][0]).max() <= 1e-4 * fmax, f"dipeptide alone vs BatchModel: energy off by {np.abs(one['energy'] - E[:, 0]).max():.1e} of {np.abs(E[:, 0]).max():.0f}, force {np.abs(one['forces'] - ref[0]['forces'][0]).max():.1e} of {fmax:.0f}")
print(f"   one system and one frame at a time: {t1 / T * 1e3:.2f} ms for {len(S)} systems, sizes {[len(a) for a in sets]}", flush=True)
for B in (1, 4, 16):
    m = MixedBatch(D, S, B); a = time.perf_counter(); m.evaluate(P, H, want); first = time.perf_counter() - a
    t = time.perf_counter(); r = m.evaluate(P, H, want); dt = time.perf_counter() - t
    dF = max(np.abs(a - b["forces"][0]).max() for a, b in zip(r["forces"], ref))
    check(np.abs(r["energy"] - E).max() <= tol and dF <= 1e-4 * fmax, f"mixed, {B} frames at once: energy off by {np.abs(r['energy'] - E).max():.1e}, force {dF:.1e}; {dt / T * 1e3:.2f} ms ({t1 / dt:.1f} x), first call {first:.0f} s")
print("mixed", "ALL PASS" if not fails else f"{fails} FAIL"); raise SystemExit(bool(fails))
