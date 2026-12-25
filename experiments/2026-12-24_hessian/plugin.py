"""ContextHessian 接真实插件:水 306 原子,两个 pair_mlp(权重、全局参数都绑 Context 参数)+ 一套弹簧;OpenMM 在 GPU(mixed),jax 求导在 CPU。
对照一:暴力对表 + float64 直接求导(不经导出路径,不用差分),两个模型按权重相加。
对照二:插件的力与同一套精确能量函数的力,在同样的 float32 坐标上做同样的中心差分后相减(差分的截断误差、跨截断、坐标舍入两边相同),6 个步长的平均不超过各次的实测散布。"""
import os, sys, time  # noqa: E401
import numpy as np, openmm as mm  # noqa: E401
from common import DIRS, config, water
from molink import compose
from molink.forces.hessian import ContextHessian
T0, fails = time.time(), 0
SOFT = [f"<repo>/experiments/2026-12-23_derivatives_batch/models/soft_{k}_sm_75" for k in "xyv"]


def check(ok, what):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}   ({time.time() - T0:.0f} s)", flush=True)


x, s = config("cubic")[2], water("cubic"); N = s.getNumParticles()
spring = mm.CustomBondForce("0.5*alpha*1000*(r-0.1)^2"); spring.addGlobalParameter("alpha", 0.2); [spring.addBond(i, i + 1) for i in range(0, N, 3)]; spring.setForceGroup(1); s.addForce(spring)
compose.attach({"molink_compose": 1, "execution": {"edge_sharing": "none", "concurrency": False}, "components": [
    {"id": "soft", "manifest": "jax_mlp", "weight": {"parameter": "mu", "default": 0.7}, "instance": {"periodic": True, "model_dirs": SOFT, "force_group": 5}},
    {"id": "b", "manifest": "jax_mlp", "weight": {"parameter": "soft", "default": 1.0}, "instance": {"periodic": True, "model_dirs": list(DIRS["b"].values()), "force_group": 5}}]}, s, log=lambda q: None)
c = mm.Context(s, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed", "DeterministicForces": "true"}); c.setPositions(x); x = c.getState(getPositions=True).getPositions(asNumpy=True)._value
force = lambda y, g=-1: (c.setPositions(y), np.asarray(c.getState(getForces=True, groups=g).getForces(asNumpy=True)._value))[1]  # noqa: E731


def fd(f, steps):
    """各步长的中心差分:(平均, 各次对平均的最大偏离, 最大步长)。截断误差与噪声都在散布里"""
    r = [(f(h) - f(-h)) / (2 * h) for h in steps]; m = np.mean(r, axis=0)
    return m, max(np.abs(q - m).max() for q in r), max(steps)


STEPS = np.geomspace(2e-4, 1e-3, 6)


def exact(v, mu, soft):
    """两个模型的 Hv,近邻是 x 处截断内的对(float32 坐标判定)"""
    import jax, jax.numpy as jnp  # noqa: E401
    from molink.jaxmlp.export import brute_pairs
    out, h = 0.0, np.array(s.getDefaultPeriodicBoxVectors()._value if hasattr(s.getDefaultPeriodicBoxVectors(), "_value") else [[q._value for q in r] if not hasattr(r, "_value") else r._value for r in s.getDefaultPeriodicBoxVectors()])
    for w, m, g in ((mu, MODELS[0], jnp.array([{"soft": soft, "alpha": c.getParameter("alpha")}[n] for n in MODELS[0].globals])), (soft, MODELS[1], None)):
        P = brute_pairs(x.astype(np.float32).astype(float), h, m.rcut_nm); i, j, inv = P[:, 0], P[:, 1], np.linalg.inv(h)

        def E(y):
            d = y[j] - y[i]; f = d @ inv; d = (f - jnp.round(f)) @ h
            return m.edge_energy(jnp.concatenate([j, i]), jnp.concatenate([i, j]), jnp.concatenate([d, -d]), jnp.ones(2 * len(P), bool), g)
        out = out + w * np.asarray(jax.jvp(jax.grad(E), (jnp.asarray(x),), (jnp.asarray(v),))[1])
    return out


def exact_force():
    """(坐标, mu, soft) → 两个模型的力,float64,全部原子对加掩码,坐标先转 float32(同插件看到的)"""
    import jax, jax.numpy as jnp  # noqa: E401
    i, j = np.triu_indices(N, 1); h = np.array([[q for q in r._value] for r in s.getDefaultPeriodicBoxVectors()]); inv = np.linalg.inv(h); src, dst = np.concatenate([j, i]), np.concatenate([i, j])

    def E(y, mu, soft):
        d = y[j] - y[i]; f = d @ inv; d = (f - jnp.round(f)) @ h; r2, out = jax.lax.stop_gradient((d * d).sum(1)), 0.0
        for w, m, g in ((mu, MODELS[0], jnp.stack([{"soft": soft, "alpha": jnp.asarray(c.getParameter("alpha"))}[n] for n in MODELS[0].globals])), (soft, MODELS[1], None)):
            on = r2 < m.rcut_nm ** 2; q = jnp.where(on[:, None], d, jnp.array([2 * m.rcut_nm, 0, 0])); out = out + w * m.edge_energy(src, dst, jnp.concatenate([q, -q]), jnp.concatenate([on, on]), g)
        return out
    f = jax.jit(lambda y, mu, soft: -jax.grad(E)(y, mu, soft)); near = lambda y: np.asarray(y).astype(np.float32).astype(float)  # noqa: E731
    by = jax.jit(lambda y, mu, soft, dmu, dsoft: jax.jvp(lambda m, q: -jax.grad(E)(y, m, q), (mu, soft), (dmu, dsoft))[1])   # ∂F/∂mu、∂F/∂soft
    return lambda y, mu, soft: np.asarray(f(near(y), mu, soft)), lambda n: np.asarray(by(jnp.asarray(x), 0.7, 1.0, float(n == "mu"), float(n == "soft")))


from molink.jaxmlp.hessian import HessianModel  # noqa: E402
MODELS = [HessianModel(d, 1).model for d in (SOFT[0], DIRS["b"]["x"])]
EF, DF = exact_force(); rng = np.random.default_rng(0); v = rng.normal(size=(2, N, 3)); v /= np.sqrt((v ** 2).sum(2)).max(1)[:, None, None]
for mu, soft in ((0.7, 1.0), (-1.5, 0.4), (0.0, 1.0)):
    c.setParameter("mu", mu); c.setParameter("soft", soft)
    for k in range(2):
        ref, e, _h = fd(lambda t: EF(x + t * v[k], mu, soft) - force(x + t * v[k], {5}), STEPS); c.setPositions(x); z = exact(v[k], mu, soft)   # 同一差分作用在两者之差上:只剩插件力的噪声
        H = ContextHessian(c, 4, 1e-4); saved = H._rest; H._rest = {}; got = H.hvp(v[k]); H._rest = saved
        check(np.abs(got - z).max() <= 1e-9 * np.abs(z).max(), f"two modules, mu {mu:g}, soft {soft:g}, direction {k}: off the exact one by {np.abs(got - z).max():.1e} of {np.abs(z).max():.0f}")
        check(np.abs(ref).max() <= e, f"   the plugin's forces differentiate to the same: mean difference {np.abs(ref).max():.2g} over {len(STEPS)} steps, scatter {e:.2g}; forces differ by {np.abs(EF(x, mu, soft) - force(x, {5})).max():.1e} of {np.abs(force(x, {5})).max():.0f}")
c.setParameter("mu", 0.7); c.setParameter("soft", 1.0); print("   " + H.plan_text().replace("\n", "\n   "), flush=True)
i, j = np.arange(0, N, 3), np.arange(0, N, 3) + 1; d = x[i] - x[j]; r = np.linalg.norm(d, axis=1, keepdims=True); w = v[0][i] - v[0][j]; n = d / r; K = 200 * ((1 - 0.1 / r) * (w - n * (n * w).sum(1, keepdims=True)) + n * (n * w).sum(1, keepdims=True)); A = np.zeros((N, 3)); A[i] += K; A[j] -= K
ref = A + exact(v[0], 0.7, 1.0); c.setPositions(x)   # 弹簧的解析式 + 两个模型的精确值
off = {q: np.abs(ContextHessian(c, 4, q).hvp(v[0]) - ref).max() for q in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)}
print("   whole Context with the springs against the exact one, by difference step: " + ", ".join(f"{q:g} nm {d:.2g}" for q, d in off.items()) + f" of {np.abs(ref).max():.0f}", flush=True)
check(off[1e-4] <= 1e-3 * np.abs(A).max(), f"at 1e-4 nm the difference part is off by {off[1e-4] / np.abs(A).max():.1e} of the springs' own {np.abs(A).max():.0f}")
H = ContextHessian(c, 4, 1e-4)
for name, step in (("mu", None), ("soft", None), ("alpha", 1e-2)):
    at = c.getParameter(name); ref, e, h = fd(lambda t: (c.setParameter(name, at + t), force(x))[1], (1e-2, 1.5e-2, 2e-2, 3e-2)); c.setParameter(name, at)
    got = H.force_parameter_derivative(name, step)
    if name != "alpha":
        z = DF(name); check(np.abs(got - z).max() <= 1e-9 * np.abs(z).max(), f"dF/d{name}: off the exact one by {np.abs(got - z).max():.1e} of {np.abs(z).max():.0f}; the plugin's difference is off by {np.abs(ref - z).max():.2g} (scatter {e:.2g})"); continue
    check(np.abs(got - ref).max() <= e, f"dF/d{name} (a model parameter and the springs, by difference): off by {np.abs(got - ref).max():.2g} of {np.abs(ref).max():.0f} (scatter of the differences {e:.2g})")
check(np.array_equal(c.getState(getPositions=True).getPositions(asNumpy=True)._value, x), "positions are restored exactly")
t = time.perf_counter(); H.hvp(v); print(f"   2 directions: {(time.perf_counter() - t) * 1e3:.0f} ms (jax on the CPU, not a speed test)")
print("plugin", "ALL PASS" if not fails else f"{fails} FAIL"); sys.exit(bool(fails))
