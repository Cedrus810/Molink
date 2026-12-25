"""链接原子的 GPU 小测试。对照:单独 5 原子模型(同一套权重)的力,用链式法则手工分回 CB、CA。
静态(按边 / 共享边)、整体平移让切断的键跨过盒边、区域内 MM 清空、NVE 漂移对照全 MM。"""
import json, os, sys, time  # noqa: E401
import numpy as np, openmm as mm  # noqa: E401
from molink import compose
from molink.doctor import device_arch
from molink.forces import quantities
H = os.path.dirname(os.path.abspath(__file__)); M, O, A = f"{H}/models", f"{H}/../2026-12-22_region/models", f"sm_{device_arch()}"
SYS = lambda: mm.XmlSerializer.deserialize(open(f"{O}/system.xml").read())  # noqa: E731
X, BOX, R = np.load(f"{O}/pos.npy"), np.load(f"{O}/box.npy"), json.load(open(f"{M}/region.json")); AT, L = R["atoms"], R["links"][0]; Q, P, D = L["inside"], L["outside"], L["distance_nm"]
PATCH, fails = [{"op": "mask_region_bonded", "atoms": AT}, {"op": "add_nonbonded_exclusions", "atoms": AT, "on_conflict": "zero"}], 0


def check(ok, what):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)


def spec(d, sharing="none", **kw):
    return {"molink_compose": 1, "execution": {"edge_sharing": sharing, "concurrency": False, **kw.pop("execution", {})}, "components": [
        {"id": "mace", "manifest": "jax_mlp", "instance": {"periodic": True, "model_dir": f"{M}/{d}_{A}", "force_group": 5}}], **kw}


def ctx(s, x, dt=5e-4):
    c = mm.Context(s, mm.VerletIntegrator(dt), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"}); c.setPositions(x)
    return c


def ef(c):
    st = c.getState(getEnergy=True, getForces=True, groups={5})
    return st.getPotentialEnergy()._value, np.asarray(st.getForces(asNumpy=True)._value)


al = mm.System(); [al.addParticle(12.0) for _ in range(5)]; al.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in BOX]); compose.attach(spec("alone"), al, log=lambda m: None); alone = ctx(al, np.load(f"{M}/pos5.npy"))


def want(x):
    """5 原子模型的能量,力分回 System:链接 H = q + D·u/|u|,u = p − q。F_p = D/|u|·(F_H − (F_H·n)n),F_q 多得 F_H − F_p"""
    u = x[P] - x[Q]; r = np.linalg.norm(u); n = u / r; alone.setPositions(np.vstack([x[AT], x[Q] + D * n])); e, f = ef(alone)
    F = np.zeros_like(x); F[AT] = f[:4]; fp = D / r * (f[4] - (f[4] @ n) * n); F[P] += fp; F[Q] += f[4] - fp
    return e, F, np.linalg.norm(fp)


e0, F0, fp = want(X); fm = np.abs(F0).max(); ref = {}
for d, sharing in (("x", "none"), ("y", "edges")):
    s = SYS(); compose.attach(spec(d, sharing, execution={"report_virial": True, "report_atom_energies": True}), s, log=lambda m: None); c = ctx(s, X); e, F = ef(c); ea, w = quantities.atom_energies(c), quantities.virial(c); ref[d] = c
    check(abs(e - e0) <= 1e-8 * abs(e0) and np.abs(F - F0).max() <= 1e-4 * fm, f"{sharing}: region with a link = the 5-atom model: energy off by {abs(e - e0):.1e} of {abs(e0):.0f} kJ/mol, force {np.abs(F - F0).max():.1e} of {fm:.0f}; force passed on to CA {fp:.0f}")
    out = np.setdiff1d(np.arange(len(X)), AT + [P]); check(not F[out].any() and np.abs(F.sum(0)).max() <= 1e-4 * fm and abs(ea.sum() - e) <= 1e-2 and not ea[np.setdiff1d(np.arange(len(X)), AT)].any(), f"{sharing}: no force on the other atoms, net force {np.abs(F.sum(0)).max():.1e}, atom energies sum to E within {abs(ea.sum() - e):.1e}")
    cpu = np.load(f"{M}/{d}/cpu_ref_a.npz"); check(np.abs(w.ravel() - cpu["virial"].ravel()).max() <= 1e-4 * np.abs(w).max(), f"{sharing}: virial vs the CPU reference {np.abs(w.ravel() - cpu['virial'].ravel()).max():.1e} of {np.abs(w).max():.0f}")
mid = (X[Q] + X[P]) / 2; k = int(np.abs(X[P] - X[Q]).argmax()); shift = np.zeros(3); shift[k] = BOX[k, k] - mid[k]; Y = X + shift; Y = Y - np.floor(Y @ np.linalg.inv(BOX)) @ BOX
for d, c in ref.items():
    c.setPositions(Y); e, F = ef(c); check(np.linalg.norm(Y[P] - Y[Q]) > 1 and abs(e - e0) <= 1e-2 and np.abs(F - F0).max() <= 1e-3 * fm, f"{d}: the cut bond crosses the box face (atoms {np.linalg.norm(Y[P] - Y[Q]):.2f} nm apart): energy off by {abs(e - e0):.1e} kJ/mol, force {np.abs(F - F0).max():.1e}")
s = SYS(); plan = compose.attach(spec("x", system_patches=PATCH), s, log=lambda m: None); inside = plan["components"][0]["region"]["mm_terms_inside"]
check(inside == {"bonded": {}, "nonbonded_pairs": 0, "constraints": 0}, f"no MM term left inside the region: {inside}")
del ref
for name in ("MM", "ML/MM with a link"):
    s = SYS()
    if name != "MM":
        compose.attach(spec("x", system_patches=PATCH), s, log=lambda m: None)
    c = ctx(s, X); c.setVelocitiesToTemperature(300, 7); it = c.getIntegrator(); it.step(400); t, E, b = [], [], []; a = time.time()
    for _ in range(40):
        it.step(100); st = c.getState(getEnergy=True, getPositions=True); y = np.asarray(st.getPositions(asNumpy=True)._value); t.append(st.getTime()._value); E.append(st.getPotentialEnergy()._value + st.getKineticEnergy()._value); b.append(np.linalg.norm(y[P] - y[Q]))
    E = np.array(E); p = np.polyfit(t, E, 1); dof = 3 * len(X) - s.getNumConstraints()
    print(f"   {name}: {(time.time() - a) / 4000 * 1e3:.2f} ms/step; drift {p[0]:+.2f} kJ/mol/ps ({p[0] / dof / 2.494 * 1e3:+.2f} mkT/ps/dof), fluctuation {np.std(E - np.polyval(p, t)):.2f} kJ/mol; CA-CB {np.mean(b):.4f} +- {np.std(b):.4f} nm", flush=True)
    check(np.isfinite(E).all(), f"{name}: 2.2 ps of NVE run")
print("links", "ALL PASS" if not fails else f"{fails} FAIL"); sys.exit(bool(fails))
