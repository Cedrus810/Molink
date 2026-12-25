"""TYK2 配体 ejm_31 的溶液腿(CPU):配体、水、离子的参数全部从结合态的 system_mm.xml 抄,只有坐标是新的。
4 nm 立方盒,0.15 mol/L NaCl(结合态同为 NaCl);配体在最前面(原子 0–31)。写 models/solvent_{mm.xml,pos.npy,region.json}。"""
import json, os  # noqa: E401
import numpy as np, openmm as mm  # noqa: E401
from openmm import app, unit as u
from molink.jaxmlp import region
H = os.path.dirname(os.path.abspath(__file__)); C, L, SALT = f"{H}/../2026-12-22_tyk2_mlmm/models", 4.0, 0.15
s = mm.XmlSerializer.deserialize(open(f"{C}/system_mm.xml").read()); X = np.load(f"{C}/pos_min.npy"); r = json.load(open(f"{C}/region.json")); lig = r["atoms"]
nb, = [f for f in s.getForces() if isinstance(f, mm.NonbondedForce)]
mass = [s.getParticleMass(i)._value for i in range(s.getNumParticles())]; q = [nb.getParticleParameters(i)[0]._value for i in range(len(mass))]
O = next(i for i in range(len(mass) - 2) if abs(q[i] + 0.834) < 1e-6 and abs(q[i + 1] - 0.417) < 1e-6 and abs(q[i + 2] - 0.417) < 1e-6)
NA, CL = (next(i for i in range(len(mass)) if q[i] == v and abs(mass[i] - w) < 0.01) for v, w in ((1.0, 22.99), (-1.0, 35.45)))
m = app.Modeller(app.Topology(), [] * u.nanometer); m.addSolvent(app.ForceField("amber14/tip3p.xml"), boxSize=mm.Vec3(L, L, L), model="tip3p")
W = np.array([list(v) for v in m.positions.value_in_unit(u.nanometer)]).reshape(-1, 3, 3)
P = X[lig] - (X[lig].min(0) + X[lig].max(0)) / 2 + L / 2
d = P[:, None] - W[:, 0][None]; d -= L * np.round(d / L); W = W[np.linalg.norm(d, axis=-1).min(0) > 0.25]
pairs = round(SALT * 0.60221 * L ** 3); far = np.linalg.norm(W[:, 0] - L / 2, axis=1); pick = np.random.default_rng(1).choice(np.flatnonzero(far > 1.2), 2 * pairs, replace=False)
ions, W = W[pick, 0], np.delete(W, pick, axis=0)
src = list(lig) + [O, O + 1, O + 2] * len(W) + [NA] * pairs + [CL] * pairs; x = np.concatenate([P, W.reshape(-1, 3), ions]); n = len(src)
blocks = [(lig, 0)] + [([O, O + 1, O + 2], 32 + 3 * k) for k in range(len(W))]   # 有键项 / 约束 / exception 的分子:(原下标, 新的起点)
t = mm.System(); [t.addParticle(mass[i]) for i in src]; t.setDefaultPeriodicBoxVectors(*(np.eye(3) * L))
inside = lambda at, b: set(at) <= set(b)  # noqa: E731
kinds = {tuple(b): None for b, _ in blocks}


def terms(count, get, k):
    """每种分子(配体、水)内部的项"""
    allt = [get(i) for i in range(count)]
    return {b: [p for p in allt if inside(p[:k], b)] for b in kinds}


con = terms(s.getNumConstraints(), s.getConstraintParameters, 2)
[t.addConstraint(*[o + b.index(a) for a in p[:2]], p[2]) for b, o in blocks for p in con[tuple(b)]]
for f in s.getForces():
    for cls, num, get, add, k in ((mm.HarmonicBondForce, "getNumBonds", "getBondParameters", "addBond", 2), (mm.HarmonicAngleForce, "getNumAngles", "getAngleParameters", "addAngle", 3), (mm.PeriodicTorsionForce, "getNumTorsions", "getTorsionParameters", "addTorsion", 4)):
        if isinstance(f, cls):
            g, T = cls(), terms(getattr(f, num)(), getattr(f, get), k); [getattr(g, add)(*[o + b.index(a) for a in p[:k]], *p[k:]) for b, o in blocks for p in T[tuple(b)]]; t.addForce(g)
    if isinstance(f, mm.NonbondedForce):
        g = mm.NonbondedForce(); g.setNonbondedMethod(f.getNonbondedMethod()); g.setCutoffDistance(f.getCutoffDistance()); g.setEwaldErrorTolerance(f.getEwaldErrorTolerance())
        g.setUseSwitchingFunction(f.getUseSwitchingFunction()); g.setSwitchingDistance(f.getSwitchingDistance()); g.setUseDispersionCorrection(f.getUseDispersionCorrection())
        [g.addParticle(*f.getParticleParameters(i)) for i in src]; T = terms(f.getNumExceptions(), f.getExceptionParameters, 2)
        [g.addException(*[o + b.index(a) for a in p[:2]], *p[2:]) for b, o in blocks for p in T[tuple(b)]]; t.addForce(g)
    if isinstance(f, mm.CMMotionRemover):
        t.addForce(mm.CMMotionRemover(f.getFrequency()))


def inner(sy, at, y):
    """配体单独(真空、不截断)的 MM 能量:两条腿的参数抄得对不对"""
    v, new = mm.System(), {a: k for k, a in enumerate(at)}; [v.addParticle(1.0) for _ in at]
    for f in sy.getForces():
        for cls, num, get, add, k in ((mm.HarmonicBondForce, "getNumBonds", "getBondParameters", "addBond", 2), (mm.HarmonicAngleForce, "getNumAngles", "getAngleParameters", "addAngle", 3), (mm.PeriodicTorsionForce, "getNumTorsions", "getTorsionParameters", "addTorsion", 4), (mm.NonbondedForce, "getNumExceptions", "getExceptionParameters", "addException", 2)):
            if isinstance(f, cls):
                g = cls(); [g.addParticle(*f.getParticleParameters(a)) for a in at] if cls is mm.NonbondedForce else None
                [getattr(g, add)(*[new[a] for a in p[:k]], *p[k:]) for p in map(getattr(f, get), range(getattr(f, num)())) if set(p[:k]) <= set(new)]; v.addForce(g)
    c = mm.Context(v, mm.VerletIntegrator(1e-3), mm.Platform.getPlatformByName("Reference")); c.setPositions(y); return c.getState(getEnergy=True).getPotentialEnergy()._value


ea, eb = inner(s, lig, X[lig]), inner(t, list(range(32)), P)
c = mm.Context(t, mm.VerletIntegrator(1e-3), mm.Platform.getPlatformByName("CPU")); c.setPositions(x); c.applyConstraints(1e-6); e0 = c.getState(getEnergy=True).getPotentialEnergy()._value
mm.LocalEnergyMinimizer.minimize(c, 10.0, 500); st = c.getState(getEnergy=True, getPositions=True); y = np.asarray(st.getPositions(asNumpy=True)._value)
g, = [f for f in t.getForces() if isinstance(f, mm.NonbondedForce)]
assert abs(ea - eb) < 1e-4 and abs(sum(g.getParticleParameters(i)[0]._value for i in range(n))) < 1e-3 and t.getNumConstraints() == len(con[tuple(lig)]) + 3 * len(W)
open(f"{H}/models/solvent_mm.xml", "w").write(mm.XmlSerializer.serialize(t)); np.save(f"{H}/models/solvent_pos.npy", y)
json.dump(region.check({"n_system": n, "atoms": list(range(32)), "symbols": r["symbols"]}), open(f"{H}/models/solvent_region.json", "w"))
print(f"{n} atoms: ligand 32, {len(W)} waters, {pairs} NaCl; constraints {t.getNumConstraints()} ({len(con[tuple(lig)])} in the ligand); ligand MM energy {eb:.4f}, in the complex {ea:.4f} kJ/mol; minimized {e0:.0f} -> {st.getPotentialEnergy()._value:.0f} kJ/mol")
