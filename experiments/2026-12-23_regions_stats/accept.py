"""P15、P16 第一步的 GPU 验收。accept.py <regions|stats|run>
regions:两个重叠区域(容斥权重 +1 +1 −1)三种边共享方式,对照 float64 直接求和(每个原子对只算一次);边表少一个原子时拒绝。
stats:边长与边梯度的 GPU 统计对照 numpy;同一构型重复取样不重复计;状态存取后接着累积。run:`molink run` 取样、写表、续跑。"""
import copy, json, os, shutil, sys  # noqa: E401
import numpy as np, openmm as mm  # noqa: E401
from molink import compose
from molink.doctor import device_arch
from molink.forces import buffer_stats, hamiltonian, lifecycle
from molink.forces.entries import module_graph
H = os.path.dirname(os.path.abspath(__file__)); M, O, A = f"{H}/models", f"{H}/../2026-12-22_region/models", f"sm_{device_arch()}"
SYS = lambda: mm.XmlSerializer.deserialize(open(f"{O}/system.xml").read())  # noqa: E731
X, BOX, TERMS = np.load(f"{O}/pos.npy"), np.load(f"{O}/box.npy"), json.load(open(f"{M}/terms.json"))
SYMBOLS, UNION = json.load(open(f"{M}/symbols.json")), sorted({i for t in TERMS for i in t["atoms"]})
PROP, HIST, RC = {"Precision": "mixed", "DeterministicForces": "true"}, {"min": 0.05, "max": 0.5, "bins": 45}, 0.5
STATS = {"every": 20, "items": [{"of": "edge_lengths", "histogram": HIST}, {"of": "edge_gradients", "component": "a"}]}
fails = 0


def check(ok, what):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)


def spec(sharing, **kw):
    return {"molink_compose": 1, "execution": {"edge_sharing": sharing, "concurrency": False}, **kw, "components": [
        {"id": t["name"], "manifest": "jax_mlp", "weight": t["weight"], "instance": {"periodic": True, "force_group": 5, "model_dirs": [f"{M}/{t['name']}_{k}_{A}" for k in "xyv"]}}
        for t in TERMS]}


def context(sp, x=X, platform="CUDA"):
    s = SYS(); plan = compose.attach(sp, s, log=lambda m: None)
    c = mm.Context(s, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName(platform), PROP if platform == "CUDA" else {}); c.setPositions(x)
    return c, plan


def driver(m, i):
    return {"system": SYS(), "positions": X, "box": BOX, "integrator": mm.VerletIntegrator(5e-4), "platform": "CUDA", "properties": PROP, "temperature": 300.0, "seed": 7}


def pairs_of(x):
    """两个区域并集里 r < rc 的对(float32 坐标相减,同模块):System 下标 i < j、边向量"""
    a = np.array(UNION); i, j = np.triu_indices(len(a), 1); p = x.astype(np.float32)
    d = (p[a[j]] - p[a[i]]).astype(float); f = d @ np.linalg.inv(BOX); d = (f - np.round(f)) @ BOX; k = (d ** 2).sum(1) < RC ** 2
    return a[i][k], a[j][k], d[k]


def model():
    from molink.jaxmlp.models import pair_mlp
    return pair_mlp.load({"params": f"{M}/pair.npz"}, SYMBOLS)


def energy_and_gradient(i, j, d, keep):
    """keep 选中的对的能量(float64)与每条边的 dE/dvec(没选中的是 0)"""
    import jax, jax.numpy as jnp  # noqa: E401
    jax.config.update("jax_enable_x64", True)
    m = model(); src, dst = jnp.asarray(np.concatenate([j, i])), jnp.asarray(np.concatenate([i, j]))
    e, g = jax.value_and_grad(lambda v: m.edge_energy(src, dst, jnp.concatenate([v, -v]), jnp.asarray(np.concatenate([keep, keep])), None))(jnp.asarray(d))
    return float(e), np.asarray(g)


CASE = sys.argv[1] if __name__ == "__main__" else ""
if CASE == "regions":
    i, j, d = pairs_of(X); sets = {t["name"]: set(t["atoms"]) for t in TERMS}
    keep = np.array([any(p in sets[r] and q in sets[r] for r in "ab") for p, q in zip(i, j)]); e0, g = energy_and_gradient(i, j, d, keep)
    F0 = np.zeros_like(X); np.add.at(F0, i, g); np.add.at(F0, j, -g); fm = np.abs(F0).max()
    print(f"   terms {[(t['name'], t['weight'], len(t['atoms'])) for t in TERMS]}; {len(i)} pairs in the union, {keep.sum()} inside a region")
    for sharing in compose.graph.SHARING:
        c, plan = context(spec(sharing)); st = c.getState(getEnergy=True, getForces=True, groups={5}); e, F = st.getPotentialEnergy()._value, np.asarray(st.getForces(asNumpy=True)._value)
        check(abs(e - e0) <= 1e-6 * abs(e0) and np.abs(F - F0).max() <= 1e-4 * fm, f"edge sharing {sharing}: every pair counted once: energy off by {abs(e - e0):.1e} of {e0:.1f} kJ/mol, force {np.abs(F - F0).max():.1e} of {fm:.0f}")
        c.getIntegrator().step(20); check(np.isfinite(c.getState(getEnergy=True).getPotentialEnergy()._value), f"edge sharing {sharing}: 20 steps run")
    print("  ", [t for t in compose.plan_text(plan).splitlines() if "overlap" in t][0])
    check(plan["region_overlaps"]["weights"] == [[1.0, plan["region_overlaps"]["n_atoms"]]], "report: total weight 1 on the shared atoms")
    inst = plan["model_groups"][0]["module_graph"]; nl = inst["modules"][0]["neighbor_lists"][0]
    check(nl["group_a"] == UNION, f"the shared edge list covers the {len(UNION)} atoms of the regions, not all {len(X)}")
    bad = copy.deepcopy(inst); bad["modules"][0]["neighbor_lists"][0]["group_a"] = UNION[1:]
    for plat in ("CUDA", "Reference"):
        s = SYS(); [s.addForce(f) for f in module_graph.build(copy.deepcopy(bad), s)]
        try:
            mm.Context(s, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName(plat), PROP if plat == "CUDA" else {}); check(False, f"{plat}: an edge list without atom {UNION[0]} was accepted")
        except Exception as ex:  # noqa: BLE001
            check("requires atoms" in str(ex), f"{plat}: an edge list without atom {UNION[0]} is refused: {str(ex)[:160]!r}")
elif CASE == "stats":
    a = set(next(t for t in TERMS if t["name"] == "a")["atoms"]); rng = np.random.default_rng(1)
    frames = [X + rng.normal(0, 0.003, X.shape) for _ in range(8)]; r, g = [], []
    for x in frames:
        i, j, d = pairs_of(x); keep = np.array([p in a and q in a for p, q in zip(i, j)])
        r.append(np.linalg.norm(d, axis=1)); g.append(np.linalg.norm(energy_and_gradient(i, j, d, keep)[1], axis=1))
    r, g = np.concatenate(r), np.concatenate(g); sp = spec("vectors", buffer_stats=STATS)

    def sample(c, xs, twice=()):
        for k, x in enumerate(xs):
            c.setPositions(x)
            for _ in range(2 if k in twice else 1):
                hamiltonian.observe(c)
    c, _p = context(sp); sample(c, frames, twice=(0, 3, 7)); out = buffer_stats.read(c); L, G = out["edge_lengths"], out["edge_gradients_a"]
    check(L["samples"] == G["samples"] == 8 and L["n"][0] == G["n"][0] == len(r), f"8 configurations, 3 of them observed twice: {L['samples']} samples, {L['n'][0]} edges (numpy {len(r)})")
    for name, got, v, tol in (("lengths", L, r, 1e-12), ("gradients", G, g, 1e-9)):
        err = {k: abs(float(got[k][0]) - f(v)) for k, f in (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max))}
        # 标准差由平方和相减得到,误差放大到 (均值/标准差)² 倍
        check(all(e <= tol * np.abs(v).max() * (1 + (v.mean() / v.std()) ** 2) for e in err.values()), f"{name}: mean {got['mean'][0]:.6g}, off from numpy by " + ", ".join(f"{k} {e:.0e}" for k, e in err.items()))
    b = np.floor((r - HIST["min"]) / ((HIST["max"] - HIST["min"]) / HIST["bins"])).astype(int); h = np.bincount(b[(b >= 0) & (b < HIST["bins"])], minlength=HIST["bins"])
    check(np.array_equal(L["counts"][0], h) and L["below"][0] == (b < 0).sum() and L["above"][0] == (b >= HIST["bins"]).sum(), f"histogram identical to numpy ({h.sum()} counts)")
    c1, _p = context(sp); sample(c1, frames[:4]); data = lifecycle.save(c1); c2, _p = context(sp); lifecycle.load(c2, data); sample(c2, frames[4:]); again = buffer_stats.read(c2)
    # 边的次序随 Context 的邻居表变,和的最后几位会不同;个数与直方图是整数,要完全相同
    whole = lambda v: np.asarray(v).dtype.kind in "iu"  # noqa: E731
    check(all(np.array_equal(out[n][k], again[n][k]) if whole(out[n][k]) else np.allclose(out[n][k], again[n][k], rtol=1e-10, atol=0) for n in out for k in out[n]),
          f"saved after 4 samples, loaded into a new Context ({len(data)} bytes), 4 more: the same statistics (counts identical, the rest to 1e-10)")
    e = [context(s_)[0].getState(getEnergy=True, groups={5}).getPotentialEnergy()._value for s_ in (spec("vectors"), sp)]
    check(abs(e[0] - e[1]) <= 1e-10 * abs(e[0]), f"the statistics modules do not change the model energy (off by {abs(e[0] - e[1]):.0e} of {abs(e[0]):.0f})")
elif CASE == "run":
    from molink.cli import main
    W = f"{H}/out/run_{A}"; shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
    json.dump(spec("vectors", buffer_stats=STATS, schedule={"report": 20, "save": 40}), open(f"{W}/spec.json", "w"))
    argv = ["run", "--manifest", f"{compose.MANIFESTS}/compose.yaml", "--instance", f"{W}/spec.json", "--driver", "accept:driver"]
    rc = [main(argv + ["--total-steps", str(n), "--out", f"{W}/{o}"]) for o, n in (("a", 120), ("b", 40), ("b", 120))]
    t = [json.load(open(f"{W}/{o}/buffer_stats.json")) for o in "ab"]; L = [x["statistics"]["edge_lengths"] for x in t]
    check(rc == [0, 0, 0] and [x["step"] for x in t] == [120, 120] and L[0]["samples"] == L[1]["samples"] == 6, f"molink run: {L[0]['samples']} samples in 120 steps, also when interrupted at step 40")
    dm = abs(L[0]["mean"][0] - L[1]["mean"][0]); check(dm <= 1e-7 * L[0]["mean"][0], f"interrupted = continuous: mean edge length {L[0]['mean'][0]:.6f} nm, off by {dm:.1e}")
elif CASE:
    raise SystemExit(f"unknown case {CASE}")
if CASE:
    print(CASE, "ALL PASS" if not fails else f"{fails} FAIL"); sys.exit(bool(fails))
