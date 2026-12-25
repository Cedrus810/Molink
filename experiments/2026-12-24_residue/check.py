"""真蛋白残基进 ML 区域(P18):check.py static | nve [步长 fs,缺省 1]。体系与区域见 prepare.py。
参照:区域原子加显式 H 的单独模型(同一套权重),力用链式法则手工分回切断的键两端;维里由这些力和坐标算;混合体系 = 全 MM − 区域内部 MM + ML。
容差:float32 坐标在 8 nm 的盒子里,同一个模型平移一个盒矢量力就差 1e-4–3e-4(experiments/2026-12-22_tyk2_mlmm/noise.py),力取 1e-3;
能量取坐标舍入(8 nm 处 4.8e-7 nm)乘各力分量绝对值之和。"""
import json
import os
import sys

import numpy as np
import openmm as mm

from molink import compose
from molink.doctor import device_arch
from molink.forces import quantities

H = os.path.dirname(os.path.abspath(__file__))
M, A, TOL, ULP = f"{H}/models", f"sm_{device_arch()}", 1e-3, 4.8e-7
X, V, BOX = (np.load(f"{M}/{k}.npy") for k in ("pos", "vel", "box"))
INV, MMXML = np.linalg.inv(BOX), f"{H}/../2026-12-22_tyk2_mlmm/models/system_mm.xml"
fails = 0


def check(ok, what):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)


def load(path):
    return mm.XmlSerializer.deserialize(open(path).read())


def patches(atoms):
    return [{"op": "mask_region_bonded", "atoms": atoms}, {"op": "add_nonbonded_exclusions", "atoms": atoms, "on_conflict": "zero"}]


def attach(s, model, patch=None, sharing="none", report=False):
    ex = {"edge_sharing": sharing, "concurrency": False, **({"report_virial": True, "report_atom_energies": True} if report else {})}
    sp = {"molink_compose": 1, "execution": ex, "components": [{"id": "mace", "manifest": "jax_mlp", "instance": {
        "periodic": True, "model_dir": f"{M}/{model}_{A}", "force_group": 5}}], **({"system_patches": patch} if patch else {})}
    return compose.attach(sp, s, log=lambda m: None)


def ctx(s, x, dt=1e-3, v=None, platform="CUDA"):
    c = mm.Context(s, mm.VerletIntegrator(dt), mm.Platform.getPlatformByName(platform), {"Precision": "mixed"} if platform == "CUDA" else {})
    c.setPositions(x)
    if v is not None:
        c.setVelocities(v)
    return c


def ef(c, **kw):
    st = c.getState(getEnergy=True, getForces=True, **kw)
    return st.getPotentialEnergy()._value, np.asarray(st.getForces(asNumpy=True)._value)


class Alone:
    def __init__(self, name):
        self.r = json.load(open(f"{M}/{name}.json"))
        s = mm.System()
        for _ in range(len(self.r["atoms"]) + len(self.r["links"])):
            s.addParticle(12.0)
        s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in BOX])
        attach(s, f"{name}_alone")
        self.c = ctx(s, np.load(f"{M}/{name}_alone.npy"))

    def __call__(self, x):
        """能量;分回 System 的力:链接 H = q + D·n,n = u/|u|,u = p − q → F_p += D/|u|·(F_H − (F_H·n)n),F_q += F_H − F_p;分给外面原子的力的大小。"""
        at, L = self.r["atoms"], self.r["links"]
        u = np.array([x[k["outside"]] - x[k["inside"]] for k in L])
        d, D = np.linalg.norm(u, axis=1)[:, None], np.array([k["distance_nm"] for k in L])[:, None]
        n = u / d
        self.c.setPositions(np.vstack([x[at], x[[k["inside"] for k in L]] + D * n]))
        e, f = ef(self.c, groups={5})
        F, fh = np.zeros_like(x), f[len(at):]
        np.add.at(F, at, f[:len(at)])
        fp = D / d * (fh - np.sum(fh * n, axis=1, keepdims=True) * n)
        np.add.at(F, [k["outside"] for k in L], fp)
        np.add.at(F, [k["inside"] for k in L], fh - fp)
        return e, F, np.linalg.norm(fp, axis=1)


def inner_mm(x, atoms):
    """区域内部的 MM,真空,Reference 平台:静电不截断(PME 的排除修正扣掉整个 1/r),LJ 按原体系的截断和开关。"""
    s, t, new = load(MMXML), mm.System(), {a: k for k, a in enumerate(atoms)}
    for _ in atoms:
        t.addParticle(1.0)
    for f in s.getForces():
        for cls, num, get, add, k in ((mm.HarmonicBondForce, "getNumBonds", "getBondParameters", "addBond", 2), (mm.HarmonicAngleForce, "getNumAngles", "getAngleParameters", "addAngle", 3),
                                      (mm.PeriodicTorsionForce, "getNumTorsions", "getTorsionParameters", "addTorsion", 4)):
            if isinstance(f, cls):
                g = cls()
                t.addForce(g)
                for i in range(getattr(f, num)()):
                    p = getattr(f, get)(i)
                    if set(p[:k]) <= set(new):
                        getattr(g, add)(*[new[a] for a in p[:k]], *p[k:])
        if isinstance(f, mm.NonbondedForce):
            q, lj = mm.NonbondedForce(), mm.NonbondedForce()
            q.setNonbondedMethod(mm.NonbondedForce.NoCutoff), lj.setNonbondedMethod(mm.NonbondedForce.CutoffNonPeriodic)
            lj.setCutoffDistance(f.getCutoffDistance()), lj.setUseSwitchingFunction(f.getUseSwitchingFunction())
            lj.setSwitchingDistance(f.getSwitchingDistance()), lj.setUseDispersionCorrection(False)
            for a in atoms:
                c, sg, ep = f.getParticleParameters(a)
                q.addParticle(c, sg, 0), lj.addParticle(0, sg, ep)
            for i in range(f.getNumExceptions()):
                a, b, qq, sg, ep = f.getExceptionParameters(i)
                if a in new and b in new:
                    q.addException(new[a], new[b], qq, sg, 0), lj.addException(new[a], new[b], 0, sg, ep)
            t.addForce(q), t.addForce(lj)
    return ef(ctx(t, x[atoms], platform="Reference"))


def static():
    em, Fm = ef(ctx(load(MMXML), X))
    for name, forms in (("ala", (("x", "none"), ("y", "edges"))), ("vallig", (("x", "none"),))):
        alone = Alone(name)
        at, L = alone.r["atoms"], alone.r["links"]
        e0, F0, fp = alone(X)
        fm, touched = np.abs(F0).max(), at + [k["outside"] for k in L]
        rest, etol = np.setdiff1d(np.arange(len(X)), touched), ULP * np.abs(F0).sum()
        s_ = (X[touched] - X[at].mean(0)) @ INV
        W0, wtol = -s_.T @ F0[touched], TOL * (np.abs(s_).T @ np.abs(F0[touched])).max()
        print(f"{name}: {len(at)} atoms, {len(L)} link H; E {e0:.3f} kJ/mol, largest force {fm:.0f}; force passed on to the atoms outside " + ", ".join(f"{v:.0f}" for v in fp), flush=True)
        for d, sharing in forms:
            s = load(f"{M}/{name}_ml.xml")
            attach(s, f"{name}_{d}", sharing=sharing, report=True)
            c = ctx(s, X)
            e, F = ef(c, groups={5})
            ea, W = quantities.atom_energies(c), quantities.virial(c)
            check(abs(e - e0) <= etol and np.abs(F - F0).max() <= TOL * fm, f"{name} {sharing}: = the model on the region + explicit H: energy {abs(e - e0):.1e} (allowed {etol:.1e}) kJ/mol, force {np.abs(F - F0).max() / fm:.1e}")
            check(not F[rest].any() and np.abs(F.sum(0)).max() <= TOL * fm and abs(ea.sum() - e) <= etol and not ea[np.setdiff1d(np.arange(len(X)), at)].any(),
                  f"{name} {sharing}: other atoms exactly 0, net force {np.abs(F.sum(0)).max():.1e} kJ/mol/nm, atom energies sum to E within {abs(ea.sum() - e):.1e}")
            W = np.asarray(W).reshape(3, 3)
            cpu = np.load(f"{M}/{name}_{d}/cpu_ref_a.npz")["virial"].reshape(3, 3)
            check(max(np.abs(W - W0).max(), np.abs(W - cpu).max()) <= wtol, f"{name} {sharing}: virial vs explicit H {np.abs(W - W0).max():.1e}, vs CPU {np.abs(W - cpu).max():.1e} (allowed {wtol:.1e}) of {np.abs(W).max():.0f} kJ/mol/nm")
            for k in L:                                                   # 整体平移,让切断的键跨过盒边,再逐原子折回
                p, q = X[k["outside"]], X[k["inside"]]
                a = int(np.abs(p - q).argmax())
                Y = X + BOX[a] * (1 - (((p + q) / 2) @ INV)[a])
                Y = Y - np.floor(Y @ INV) @ BOX
                c.setPositions(Y)
                e, F = ef(c, groups={5})
                far = np.linalg.norm(Y[k["outside"]] - Y[k["inside"]])
                check(far > 1 and abs(e - e0) <= 2 * etol and np.abs(F - F0).max() <= TOL * fm, f"{name} {sharing}: cut bond {k['inside']}-{k['outside']} across the box face ({far:.1f} nm apart): energy {abs(e - e0):.1e} kJ/mol, force {np.abs(F - F0).max() / fm:.1e}")
            del c
        s = load(f"{M}/{name}_ml.xml")
        left = attach(s, f"{name}_x", patches(at))["components"][0]["region"]["mm_terms_inside"]
        check(left == {"bonded": {}, "nonbonded_pairs": 0, "constraints": 0}, f"{name}: MM terms left inside the region: {left}")
        eh, Fh = ef(ctx(s, X))
        ei, Fi = inner_mm(X, at)
        want = Fm + F0
        want[at] -= Fi
        de, d = abs((eh - em) - (e0 - ei)), np.abs(Fh - want).max()
        check(de <= 0.1 and d <= TOL * np.abs(want).max(), f"{name}: hybrid = MM(all) - MM(region) + ML: energy {de:.1e} kJ/mol (MM inside {ei:.2f}), force {d:.1e} of {np.abs(want).max():.0f} kJ/mol/nm")


def nve(dt):
    L = {n: json.load(open(f"{M}/{n}.json"))["links"] for n in ("ala", "vallig")}
    cut = [(n, k["inside"], k["outside"]) for n in L for k in L[n]]
    for name in ("MM", "ala", "vallig"):
        s = load(MMXML if name == "MM" else f"{M}/{name}_ml.xml")
        for i in reversed(range(s.getNumForces())):
            if isinstance(s.getForce(i), mm.CMMotionRemover):
                s.removeForce(i)
        if name != "MM":
            attach(s, f"{name}_x", patches(json.load(open(f"{M}/{name}.json"))["atoms"]))
        c = ctx(s, X, dt * 1e-3, V)
        it, t, E, b = c.getIntegrator(), [], [], []
        it.step(int(1000 / dt))
        for _ in range(100):
            it.step(int(50 / dt))
            st = c.getState(getEnergy=True, getPositions=True)
            y = np.asarray(st.getPositions(asNumpy=True)._value)
            t.append(st.getTime()._value), E.append(st.getPotentialEnergy()._value + st.getKineticEnergy()._value)
            b.append([np.linalg.norm(y[i] - y[j]) for _n, i, j in cut])
        E, b = np.array(E), np.array(b)
        p = np.polyfit(t, E, 1)
        print(f"{name}, {dt:g} fs, 5 ps: total energy drift {p[0]:+.2f} kJ/mol/ps, fluctuation {np.std(E - np.polyval(p, t)):.2f} kJ/mol; cut bonds (nm) "
              + ", ".join(f"{n} {i}-{j} {m:.4f}+-{d:.4f}" for (n, i, j), m, d in zip(cut, b.mean(0), b.std(0)) if name in ("MM", n)), flush=True)
        check(np.isfinite(E).all(), f"{name}: finite")


static() if sys.argv[1] == "static" else nve(float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
print(sys.argv[1], "ALL PASS" if not fails else f"{fails} FAIL")
sys.exit(bool(fails))
