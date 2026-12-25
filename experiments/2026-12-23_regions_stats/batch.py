"""P13 的 GPU 验收(openmm_dev_cueq)。batch.py <cells|reserve>
cells:元胞表。2269 原子时与全部原子对的边表逐位相同;盒子复制 2³、3³ 倍(18152、61263 原子)时能量是 8、27 倍、力与原来的相同。
reserve:MACE-OFF 上换 6 组体系,留了位的不重编,结果与每组单独新建的相同。"""
import json, os, sys, time  # noqa: E401
import numpy as np  # noqa: E401
from molink.jaxmlp.batch import BatchModel, MixedBatch
H = os.path.dirname(os.path.abspath(__file__)); M, O = f"{H}/models", f"{H}/../2026-12-22_region/models"
X, BOX, SYMBOLS, fails = np.load(f"{O}/pos.npy"), np.load(f"{O}/box.npy"), json.load(open(f"{M}/symbols.json")), 0


def check(ok, what):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)


if sys.argv[1] == "cells":
    def model(k, **kw):   # BatchModel 只读 meta.json;边数容量的起始值不够时自己放大
        d, n = f"{H}/out/tile_{k}", len(X) * k ** 3; os.makedirs(d, exist_ok=True)
        json.dump({"format": "molink.jaxmlp/1", "form": "edges", "model": "pair_mlp", "model_adapter": "molink.jaxmlp.models.pair_mlp:load", "model_config": {"params": f"{M}/pair.npz"},
                   "n_atoms": n, "periodic": True, "symbols": ",".join(SYMBOLS * k ** 3), "rcut_nm": 0.5, "capacity": 40 * n, "pair_capacity": 40 * n, "globals": [], "globals_default": []}, open(f"{d}/meta.json", "w"))
        return BatchModel(d, 1, **kw)
    T, rng = 4, np.random.default_rng(1); x = X + rng.normal(0, 0.002, (T,) + X.shape); h = np.array([BOX] * T); want = ("energy", "forces")
    a, c = model(1, neighbors="all"), model(1, neighbors="cells"); x32 = x.astype(np.float32)
    (ea, na), (ec, nc) = a._edges(x32, h), c._edges(x32, h)
    check(np.array_equal(ea, ec) and np.array_equal(na, nc), f"{len(X)} atoms: the edge tables are bitwise the same ({int(np.asarray(na)[0, 0])} edges, {c.near.cell_capacity} slots per cell)")
    ref = a.evaluate(x, h, want=want); fm, eps = np.abs(ref["forces"]).max(), np.finfo(np.float32).eps
    for k in (1, 2, 3):
        shift = np.array([[i, j, l] for i in range(k) for j in range(k) for l in range(k)], float) @ BOX; y = np.concatenate([x + s for s in shift], axis=1)
        m = model(k); m.evaluate(y, h * k, want=want); t = time.perf_counter(); r = m.evaluate(y, h * k, want=want); dt = (time.perf_counter() - t) / T
        n = y.shape[1]; tol = 10 * np.sqrt(3 * n) * np.sqrt((ref["forces"] ** 2).mean()) * eps * np.abs(y).max()   # float32 坐标的舍入 × 力,按随机累加
        dE, dF = np.abs(r["energy"] - k ** 3 * ref["energy"]).max(), np.abs(r["forces"] - np.concatenate([ref["forces"]] * k ** 3, axis=1)).max()
        check(dE <= tol and dF <= 1e-4 * fm, f"{n} atoms ({m.near.mode}): energy = {k ** 3} x within {dE:.1e} kJ/mol (allowed {tol:.1e}), force {dF:.1e} of {fm:.0f}; {dt * 1e3:.1f} ms per frame")
    check(m.near.mode == "cells" and m.near._all is None, "the large system uses the cells and never builds the table of all pairs")
else:
    D = next(p for p in (f"{O}/mace_alone_sm_75", f"{O}/mace_alone") if os.path.isfile(f"{p}/meta.json")); pep = json.load(open(f"{O}/region.json"))["atoms"]
    near = sorted((i for i in range(len(X) - 2) if SYMBOLS[i] == "O" and i not in pep and SYMBOLS[i + 1] == SYMBOLS[i + 2] == "H"), key=lambda i: np.linalg.norm(X[i] - X[pep].mean(0)))
    water = lambda a, b: [j for i in near[a:b] for j in (i, i + 1, i + 2)]  # noqa: E731
    groups = [[pep + water(0, 6)], [pep, water(0, 8)], [water(3, 15)], [pep + water(0, 2), water(5, 9), water(9, 10)], [water(0, 1)] * 4, [pep, pep, water(4, 6)]]   # 原子对最多的在前:之后没有容量要放大
    T, rng, want = 8, np.random.default_rng(2), ("energy", "forces"); m, late = None, []
    for k, g in enumerate(groups):
        S = [[SYMBOLS[i] for i in a] for a in g]; P = [X[a] + rng.normal(0, 0.003, (T, len(a), 3)) for a in g]; B = [np.array([BOX] * T)] * len(g)
        t = time.perf_counter()
        if m is None:
            m = MixedBatch(D, S, 4, pair_capacity=3000, reserve={"atoms": 90, "systems": 4})
        else:
            m.set_systems(S)
        r = m.evaluate(P, B, want=want); dt = time.perf_counter() - t; late.append(dt)
        t = time.perf_counter(); q = MixedBatch(D, S, 4).evaluate(P, B, want=want); fresh = time.perf_counter() - t
        E, fm = np.abs(q["energy"]).max(), max(np.abs(f).max() for f in q["forces"]); dE, dF = np.abs(r["energy"] - q["energy"]).max(), max(np.abs(a - b).max() for a, b in zip(r["forces"], q["forces"]))
        check(dE <= 1e-6 * E and dF <= 1e-4 * fm, f"group {k}, sizes {[len(a) for a in g]}: energy off by {dE:.1e} of {E:.0f}, force {dF:.1e} of {fm:.0f}; {dt:.2f} s (a new MixedBatch: {fresh:.1f} s)")
    n = {key: f._cache_size() for key, f in m._made.items()}
    print(f"   compiled versions: {n}")
    check(list(n.values()) == [1] and m.reserve == {"atoms": 90, "systems": 4}, f"compiled once for all {len(groups)} groups; first group {late[0]:.1f} s, the others {[round(v, 2) for v in late[1:]]} s")
print(sys.argv[1], "ALL PASS" if not fails else f"{fails} FAIL"); sys.exit(bool(fails))
