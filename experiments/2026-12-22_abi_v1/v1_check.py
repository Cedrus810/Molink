"""ABI v1 验收(docs/DESIGN_2026-12-18_ABI_V1_CONVERGENCE.md §4)。探针 sdk/examples/abi_v1_probe:FP64 解析对势,三种力格式各一个库。
体系:200 个随机粒子,三斜盒,坐标可精确表示成 float32(所以参照与模块看到的坐标相同),NonbondedForce 参数全 0(只为让 System 是周期的)。
  V4 力格式:float64 / int64 定点的力对 numpy FP64 参照,最大绝对误差 ≤ 2·2^-32(OpenMM 力缓冲的定点截断 1 个单位,参照与模块的
     FP64 舍入再留 1 个);float32 的误差照实列出。三个模块混在一个 Force 里、开并发、开异步,与同步逐位相同。CUDA mixed 与 Reference。
  V5 维里对 numpy 解析式、每原子能量对解析式与总能量:相对误差 ≤ N·ε64;解析维里对 numpy 五点差分 ≤ 1e-6。
  V2 统一状态检查:两个 Context,A 注入出错(探针 fail_at;jax_mlp 边容量溢出),A 的提交前检查报错、B 通过。登记的旧检查全部清空,
     只剩插件的 checkModuleStatuses。
  V3 "triclinic": false 的模块:默认盒是三斜 / 运行中换成三斜盒都报错;长方盒正常。
  V6 XML:新开关存读一致;不开时版本号不变。另:没声明能给维里的模块(jax_mlp、旧库)在 setReportVirial 时被点名拒绝。
用法:v1_check.py <out.json>;环境变量 PROBE_DIR、JAX_LIB、EB_LIB、OLD_JAX_LIB、OLD_EB_LIB、MOLINK_PJRT_PLUGIN。"""
import json
import os
import sys

import numpy as np
import openmm as mm
import openmm.unit as u
import yaml

from molink.forces import attach
from molink.runtime import commit_checks

P = os.environ["PROBE_DIR"]
LIB = {k: f"{P}/libmolink_abi_v1_probe_{k}.so" for k in ("f32", "f64", "fixed64", "ortho")}
MANIFEST = yaml.safe_load(open("<repo>/molink/forces/manifests/module_graph.yaml"))
KJ, KJNM = u.kilojoule_per_mole, u.kilojoule_per_mole / u.nanometer
N, EPS, RC, ULP = 200, 5.0, 1.0, 2.0 ** -32
TRI = np.array([[3.0, 0, 0], [0.75, 2.75, 0], [-0.5, 0.5, 2.5]])
RECT = np.diag([3.0, 2.75, 2.5])
FRAC = np.random.default_rng(7).uniform(0.01, 0.99, (N, 3))
fails, out = 0, {}


def check(ok, what):
    global fails
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}", flush=True)
    fails += 0 if ok else 1


def reference(x, h):
    d = x[None] - x[:, None]                       # d[i, j] = x_j - x_i
    s = d @ np.linalg.inv(h)
    d = (s - np.rint(s)) @ h
    r2 = (d ** 2).sum(-1)
    np.fill_diagonal(r2, np.inf)
    w = np.where(r2 < RC ** 2, 1 - r2 / RC ** 2, 0.0)
    g = (-6 * EPS / RC ** 2 * w ** 2)[..., None] * d
    ae = 0.5 * EPS * (w ** 3).sum(1)
    return ae.sum(), g.sum(1), np.linalg.inv(h).T @ (0.5 * np.einsum("ija,ijb->ab", d, g)), ae


def system(h, periodic=True, n=N):
    s = mm.System()
    for _ in range(n):
        s.addParticle(12.0)
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in h])
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic if periodic else mm.NonbondedForce.NoCutoff)
    nb.setCutoffDistance(1.0)
    for _ in range(n):
        nb.addParticle(0.0, 0.1, 0.0)
    s.addForce(nb)
    return s


def graph(libs, group=1, **kw):
    return {"force_group": group, "modules": [{"library": LIB[k], "config": {"eps": EPS, "rc": RC, **c}} for k, c in libs], **kw}


def context(insts, h=TRI, platform="CUDA", sys_=None):
    s = sys_ or system(h)
    idx = [attach(s, MANIFEST, i)[0] for i in insts]
    c = mm.Context(s, mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName(platform),
                   {"Precision": "mixed"} if platform == "CUDA" else {})
    import molinkforce
    return c, [molinkforce.MOLINKForce.cast(s.getForce(i)) for i in idx], s


def grp(c, g=1):
    st = c.getState(getEnergy=True, getForces=True, groups={g})
    return st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM))


def seen(c):
    """模块看到的坐标:getState 的位置取 float32。"""
    return np.asarray(c.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)).astype(np.float32).astype(float)


def raises(fn, needle, what):
    try:
        fn()
        check(False, f"{what}: no error")
    except Exception as e:  # noqa: BLE001
        check(needle in str(e), f"{what}: {' / '.join(t.strip() for t in str(e).splitlines()[:3])[:260]}")


X = (FRAC @ TRI).astype(np.float32).astype(float)
E0, F0, V0, A0 = reference(X, TRI)
fr = X @ np.linalg.inv(TRI)
fd, d = np.zeros((3, 3)), 1e-3
for a in range(3):
    for b in range(3):
        v = []
        for k in (1, 2, -1, -2):
            h = TRI.copy()
            h[a, b] += k * d
            v.append(reference(fr @ h, h)[0])
        fd[a, b] = (-v[1] + 8 * v[0] - 8 * v[2] + v[3]) / (12 * d)

print(f"V4 / V5: E = {E0:.6f}, max|F| = {np.abs(F0).max():.3f}, max|dE/dh| = {np.abs(V0).max():.3f}")
rfd = float(np.abs(fd - V0).max() / np.abs(V0).max())
check(rfd <= 1e-6, f"analytic dE/dh vs numpy finite differences: {rfd:.2e}")
rel = lambda a, b: float(np.abs(np.asarray(a) - b).max() / np.abs(b).max())  # noqa: E731
eps = N * np.finfo(float).eps
for plat in ("CUDA", "Reference"):
    for k in ("f32", "f64", "fixed64"):
        c, (f,), _ = context([graph([(k, {})], report_virial=True, report_atom_energies=True)], platform=plat)
        c.setPositions(X)
        raises(lambda: f.getModuleVirial(c), "one force evaluation", f"{plat} {k}: virial before any evaluation") if k == "f64" else None
        e, F = grp(c)
        # 参照用 Context 里的坐标:mixed 精度下 OpenMM 把原子折回盒子时 float32 主坐标有一次舍入(约 1e-7 nm),模块看到的是舍入后的
        E0, F0, V0, A0 = reference(seen(c), TRI)
        err = float(np.abs(F - F0).max())
        vir, ae = np.array(f.getModuleVirial(c)).reshape(3, 3), np.array(f.getModuleAtomEnergies(c))
        info = json.loads(f.getModuleInfo(c))
        out[f"{plat}/{k}"] = {"force_abs": err, "force_rel": err / np.abs(F0).max(), "energy_rel": abs(e - E0) / E0, "virial_rel": rel(vir, V0),
                              "atom_rel": rel(ae, A0), "sum_rel": abs(ae.sum() - e) / E0, "force_buffer": info["force_buffer"]}
        r = out[f"{plat}/{k}"]
        what = (f"{plat} {k} ({info['force_buffer']}): force error {err:.2e} (rel {r['force_rel']:.2e}), virial {r['virial_rel']:.1e}, "
                f"atom energies {r['atom_rel']:.1e}, sum - E {r['sum_rel']:.1e}")
        check((k == "f32" or err <= 2 * ULP) and max(r["energy_rel"], r["virial_rel"], r["atom_rel"], r["sum_rel"]) <= eps, what)
        del c, f
mix = [("f32", {}), ("f64", {}), ("fixed64", {})]
c, fs, _ = context([graph(mix, 1), graph(mix, 2, concurrent_modules=True), graph(mix, 3, async_execution=True),
                    graph([mix[0]], 4), graph([mix[1]], 5), graph([mix[2]], 6)])
c.setPositions(X)
r = [grp(c, g) for g in range(1, 7)]
check(np.array_equal(r[0][1], r[1][1]) and np.array_equal(r[0][1], r[2][1]) and r[0][0] == r[1][0],
      "three formats in one Force: concurrent and async forces bitwise equal to the single stream")
check(float(np.abs(r[0][1] - (r[3][1] + r[4][1] + r[5][1])).max()) <= 1e-12, "mixed Force = sum of three separate Forces")
c.getIntegrator().step(200)
err = float(np.abs(grp(c, 6)[1] - reference(seen(c), TRI)[1]).max())
check(err <= 2 * ULP, f"fixed64 after 200 steps (atoms reordered): force error {err:.2e}")
del c, fs

print("V2: module status check without any registered check")
ca, _, _ = context([graph([("f32", {}), ("f64", {"fail_at": 3})])])
cb, (fb,), _ = context([graph([("f32", {}), ("f64", {})])])
commit_checks._checks.clear()
for cc in (ca, cb):
    cc.setPositions(X)
sa, sb = commit_checks.scopes_of(ca), commit_checks.scopes_of(cb)
grp(ca), grp(cb), commit_checks.run(sa)
check(fb.checkModuleStatuses(cb) == 2, "healthy modules pass; both export check_status")
for cc in (ca, cb) * 3:
    cc.getIntegrator().step(1)
raises(lambda: commit_checks.run(sa), "module 1 (", "Context A (injected failure)")
commit_checks.run(sb)
check(True, "Context B unaffected")
del ca, cb, fb

SE = "<repo>/experiments/2026-12-16_shared_edges"
q = np.load("<home>/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
WBOX, WPOS = q["cubic/box"], np.load("<repo>/experiments/2026-11-19_dpa4_openmm/inputs/cubic_pos.npy")


def jax_graph(jax, eb, model, cap, **kw):
    cfg = {"plugin": os.environ["MOLINK_PJRT_PLUGIN"], "executable": f"{SE}/{model}/model.pjrt", "meta": f"{SE}/{model}/meta.json"}
    return {"force_group": 1, "shared_buffers": [{"name": "e", "dtype": "int32", "count": 2 * cap}, {"name": "n", "dtype": "int32", "count": 2}],
            "modules": [{"library": eb, "config": {"rcut_nm": 0.5, "capacity": cap, "edges": "e", "count": "n"}, "outputs": ["e", "n"],
                         "produces_forces": False, "neighbor_lists": [{"name": "nl", "group_a": "all", "d_max": 0.5}]},
                        {"library": jax, "config": cfg, "inputs": ["e", "n"]}], **kw}


def water():
    s = system(WBOX, n=len(WPOS))
    s.getForce(0).setCutoffDistance(0.6)
    return s


JX, EB, OJ, OE = (os.environ[k] for k in ("JAX_LIB", "EB_LIB", "OLD_JAX_LIB", "OLD_EB_LIB"))
ca, _, _ = context([jax_graph(JX, EB, "y_small", 5000)], sys_=water())
cb, (fb,), _ = context([jax_graph(JX, EB, "y_shared", 9000)], sys_=water())
commit_checks._checks.clear()
for cc in (ca, cb):
    cc.setPositions(WPOS)
    cc.getIntegrator().step(1)
raises(lambda: commit_checks.run(commit_checks.scopes_of(ca)), "exceeded the exported capacity", "jax_mlp overflow in Context A")
commit_checks.run(commit_checks.scopes_of(cb))
check(json.loads(fb.getModuleInfo(cb, 1))["check_status"], "jax_mlp in Context B unaffected")
en = grp(cb)
del ca, cb, fb
co, (fo,), _ = context([jax_graph(OJ, OE, "y_shared", 9000)], sys_=water())   # V1:旧库 + 新插件
co.setPositions(WPOS)
co.getIntegrator().step(1)
eo = grp(co)
check(json.loads(fo.getModuleInfo(co, 1))["capabilities"] is None and rel(eo[1], en[1]) < 1e-5,
      f"module libraries built before still load; force vs new libraries {rel(eo[1], en[1]):.1e}")
del co, fo
raises(lambda: context([jax_graph(JX, EB, "y_shared", 9000, report_virial=True)], sys_=water()), "does not list \"virial\"", "virial asked of jax_mlp")
raises(lambda: context([jax_graph(OJ, OE, "y_shared", 9000, report_atom_energies=True)], sys_=water()), "does not list \"atom_energies\"",
       "atom energies asked of an old library")

print("V3: a module that states triclinic = false")
raises(lambda: context([graph([("ortho", {})])]), "\"triclinic\": false", "triclinic default box (CUDA)")
raises(lambda: context([graph([("ortho", {})])], platform="Reference"), "\"triclinic\": false", "triclinic default box (Reference)")
c, _, _ = context([graph([("ortho", {})])], h=RECT)
c.setPositions(X)
grp(c)
check(True, "rectangular box runs (CUDA; OpenMM itself refuses a later change to a triclinic box there)")
c, _, _ = context([graph([("ortho", {})])], h=RECT, platform="Reference")
c.setPositions(X)
grp(c)
c.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in TRI])
raises(lambda: grp(c), "not rectangular", "box changed to triclinic later (Reference)")
del c

print("V6: XML")
_, (f,), s = context([graph([("f64", {})], report_virial=True)])
xml = mm.XmlSerializer.serialize(s)
s2 = mm.XmlSerializer.deserialize(xml)
import molinkforce  # noqa: E402
f2 = molinkforce.MOLINKForce.cast(s2.getForce(1))
check(mm.XmlSerializer.serialize(s2) == xml and f2.getReportVirial() and not f2.getReportAtomEnergies(), "switches survive a round trip")
_, _, s = context([graph([("f64", {})])])
check("reportVirial" not in mm.XmlSerializer.serialize(s), "not written when off")
out["pass"] = fails == 0
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("ALL PASS" if fails == 0 else f"{fails} FAIL")
sys.exit(1 if fails else 0)
