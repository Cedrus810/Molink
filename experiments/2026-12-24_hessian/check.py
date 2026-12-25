"""P22 二阶导数,MACE:水里的丙氨酸二肽(2269 原子),22 个原子用 MACE-OFF24 medium(naive),其余 Amber。
对照:同一模型 float64 版的 Hv;float64 版自己再与它的力的差分比(独立于 jvp)。力场部分的对照:OpenMM double 精度的差分;力场加了 LJ 开关函数、
Ewald 容限取 1e-6,因为原样的力在截断处有跳变,差分会把它放大(mm_step.py、out/mm_step_181.txt)。
OpenMM 在 GPU;jax 按 JAX_PLATFORMS 在 CPU 或 GPU(run_gpu.sh)。速度只在 jax 用 GPU 时有意义。"""
import importlib.util, json, os, sys, tempfile, time  # noqa: E401
import numpy as np, openmm as mm  # noqa: E401
from molink import compose
from molink.forces.hessian import ContextHessian
from molink.jaxmlp.hessian import HessianModel
sp_ = importlib.util.spec_from_file_location("region_check", "<repo>/experiments/2026-12-22_region/check.py")
src = open(sp_.origin, encoding="utf-8").read().split("\ndef inner_mm")[0]; R = {"__file__": sp_.origin}; exec(compile(src, sp_.origin, "exec"), R)   # 只取体系与配置
X, BOX, PEP, fails, T0 = R["X"].astype(np.float32).astype(float), R["BOX"], np.array(R["PEP"]), 0, time.time()   # float32 坐标:插件与 jax 看到的完全相同
MODEL = R["SPEC"]()["components"][0]["instance"]["model_dir"]; N = len(X)


def check(ok, what):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}   ({time.time() - T0:.0f} s)", flush=True)


import jax  # noqa: E402
print("jax", jax.__version__, jax.devices(), os.path.basename(MODEL), flush=True)
tmp = tempfile.mkdtemp(); meta = json.load(open(f"{MODEL}/meta.json")); meta["model_config"]["dtype"] = "float64"; json.dump(meta, open(f"{tmp}/meta.json", "w"))
m, d64, rng = HessianModel(MODEL, 16), HessianModel(tmp, 16), np.random.default_rng(0)
v = np.zeros((3, N, 3)); v[:, PEP] = rng.normal(size=(3, len(PEP), 3)); v /= np.sqrt((v ** 2).sum(2)).max(1)[:, None, None]
a, z = (q.hvp(X[None], BOX[None], v[None], want=("energy", "forces", "hvp")) for q in (m, d64)); Hv, Z = a["hvp"][0], z["hvp"][0]; top = np.abs(Z).max()
F = lambda x: d64.hvp(x[None], BOX[None], want=("forces",))["forces"][0]  # noqa: E731
for k in range(3):
    f = lambda h: -(F(X + h * v[k]) - F(X - h * v[k])) / (2 * h)  # noqa: E731,B023
    p, q = f(1e-5), f(2e-5); err = np.abs(p - q).max()
    check(np.abs((4 * p - q) / 3 - Z[k]).max() <= err, f"MACE float64, direction {k}: Hv against the difference of its forces: off by {np.abs((4 * p - q) / 3 - Z[k]).max():.1e} of {np.abs(Z[k]).max():.0f} kJ/mol/nm^2 (difference error {err:.1e})")
print(f"   float32 model against float64: forces {np.abs(a['forces'] - z['forces']).max() / np.abs(z['forces']).max():.1e}, Hv {np.abs(Hv - Z).max() / top:.1e} (relative to the largest element)", flush=True)
check(not Hv[:, np.setdiff1d(np.arange(N), PEP)].any(), "rows outside the region are zero")
D = m.operator(X, BOX).dense(); D64 = d64.operator(X, BOX).dense(); s = np.abs(D64).max()
for name, M in (("float32", D), ("float64", D64)):
    print(f"   66 x 66 matrix, {name}: asymmetry {np.abs(M - M.T).max() / s:.1e}, rigid translation {np.abs(M @ np.tile(np.eye(3), (22, 1))).max() / s:.1e} of the largest element ({s:.0f})", flush=True)

def smooth():
    s = R["SYS"](); f, = [q for q in s.getForces() if isinstance(q, mm.NonbondedForce)]; f.setUseSwitchingFunction(True); f.setSwitchingDistance(0.75); f.setEwaldErrorTolerance(1e-6); return s


ml, mmonly = smooth(), smooth(); compose.attach(R["SPEC"](system_patches=R["PATCH"]), ml, log=lambda q: None)
from molink.system_patch import apply_patches  # noqa: E402
apply_patches(mmonly, R["PATCH"]); c = R["ctx"](ml, X); dbl = mm.Context(mmonly, mm.VerletIntegrator(1e-3), mm.Platform.getPlatformByName("CUDA"), {"Precision": "double"})
g = np.asarray(c.getState(getForces=True, groups={5}).getForces(asNumpy=True)._value); print(f"   the plugin's model forces against float64: {np.abs(g - z['forces'][0]).max():.1e} of {np.abs(g).max():.0f} kJ/mol/nm", flush=True)
force = lambda x: (dbl.setPositions(x), np.asarray(dbl.getState(getForces=True).getForces(asNumpy=True)._value))[1]  # noqa: E731
w = rng.normal(size=(N, 3)); w /= np.sqrt((w ** 2).sum(1)).max(); H = ContextHessian(c, 16, 3e-4)
for name, d in (("all atoms move", w), ("only the peptide moves", v[0])):
    f = lambda h: -(force(X + h * d) - force(X - h * d)) / (2 * h)  # noqa: E731,B023
    p, q = f(1e-4), f(3e-4); inner = d64.hvp(X[None], BOX[None], (d * np.isin(np.arange(N), PEP)[:, None])[None])["hvp"][0]; ref, off = p + inner, {}
    for h in (1e-5, 1e-4, 3e-4, 1e-3):
        H.step = h; off[h] = np.abs(H.hvp(d) - ref).max(1)
    print(f"   whole Context (mixed), {name}: off by (largest / median over atoms) " + ", ".join(f"{e.max():.2g} / {np.median(e):.2g} (step {h:g})" for h, e in off.items()) + f"; largest element {np.abs(ref).max():.0f}; two steps of the reference differ by {np.abs(p - q).max():.2g}", flush=True)
    check(off[3e-4].max() <= 1e-3 * np.abs(ref).max(), f"   at 3e-4 nm: {off[3e-4].max() / np.abs(ref).max():.1e} of the largest element")
H.step = 3e-4
print("   " + H.plan_text().replace("\n", "\n   "), flush=True)

if jax.devices()[0].platform != "cpu":
    med = lambda f, n=15: (f(), np.median([(lambda a: (f(), time.perf_counter() - a)[1])(time.perf_counter()) for _ in range(n)]))[1] * 1e3  # noqa: E731
    for B in (1, 16, 64):
        q = HessianModel(MODEL, B); d = rng.normal(size=(1, B, N, 3)); y = med(lambda: q.hvp(X[None], BOX[None], d)); print(f"   {B} directions at once: {y:.2f} ms, {y / B:.3f} ms per direction", flush=True)
    q = HessianModel(MODEL, 1); print(f"   forces only: {med(lambda: q.hvp(X[None], BOX[None], want=('forces',))):.2f} ms", flush=True)
print("mace", "ALL PASS" if not fails else f"{fails} FAIL"); sys.exit(bool(fails))
