"""TYK2–ejm_31(34078 原子)的普通 System、坐标与配体区域文件。只用 CPU。
来源:用户的 cuPotential 分支 data/tyk2_alchemical/abfe(OpenFE 基准,Amber14 + TIP3P + OpenFF 2.2.1,PME 0.9 nm,HMR 3 amu,X–H 约束)。那是炼金术体系:
配体电荷在 lambda_electrostatics 的 offset 里,配体 LJ 在 CustomNonbondedForce / CustomBondForce 里。这里放回一个 NonbondedForce,
再在同一坐标下与原体系 lambda = 1 时比能量和力。配体的 X–H 约束在 system_ml.xml 里去掉(给 ML 用;MM 里没有这些键的键能项)。"""
import gzip, json, os
import numpy as np, openmm as mm
from openmm import unit as u
from molink.jaxmlp import region
H = os.path.dirname(os.path.abspath(__file__)); D = "<home>/cuPotential/data/tyk2_alchemical"
LIG = json.load(open(f"{D}/manifest.json"))["systems"]["abfe"]["metadata"]["alchemical_atoms"]; lig = set(LIG)
load = lambda: mm.XmlSerializer.deserialize(gzip.open(f"{D}/abfe/system.xml.gz", "rt").read())  # noqa: E731
z = np.load(f"{D}/abfe/positions.npz"); X, BOX = z["positions_nm"], z["box_vectors_nm"]
a = load(); n = a.getNumParticles()
nbs = [f for f in a.getForces() if isinstance(f, mm.NonbondedForce)]; cust = [f for f in a.getForces() if isinstance(f, mm.CustomNonbondedForce)]
cb = [f for f in a.getForces() if isinstance(f, mm.CustomBondForce)]; (nb,) = nbs
names = [cust[0].getPerParticleParameterName(k) for k in range(cust[0].getNumPerParticleParameters())]; print("custom LJ parameters", names, "| bond", [cb[1].getPerBondParameterName(k) for k in range(cb[1].getNumPerBondParameters())])
off = {}
for k in range(nb.getNumParticleParameterOffsets()):
    p, i, q, s, e = nb.getParticleParameterOffset(k); assert p == "lambda_electrostatics" and i in lig and s == 0 and e == 0; off[i] = q
xoff = {}
for k in range(nb.getNumExceptionParameterOffsets()):
    p, i, q, s, e = nb.getExceptionParameterOffset(k); assert p == "lambda_electrostatics" and s == 0 and e == 0; xoff[i] = q
s = mm.System(); s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in BOX])
for i in range(n):
    s.addParticle(a.getParticleMass(i))
new = mm.NonbondedForce(); new.setNonbondedMethod(mm.NonbondedForce.PME); new.setCutoffDistance(nb.getCutoffDistance()); new.setEwaldErrorTolerance(nb.getEwaldErrorTolerance())
new.setUseSwitchingFunction(nb.getUseSwitchingFunction()); new.setSwitchingDistance(nb.getSwitchingDistance()); new.setUseDispersionCorrection(True); new.setName("NonbondedForce")
for i in range(n):
    q, sg, ep = [v._value for v in nb.getParticleParameters(i)]
    if i in lig:
        assert ep == 0; par = dict(zip(names, cust[0].getParticleParameters(i))); q, sg, ep = q + off.get(i, 0.0), par["sigma"], par["epsilon"]
    new.addParticle(q, sg, ep)
lj14 = {}
for f in cb:
    pn = [f.getPerBondParameterName(k) for k in range(f.getNumPerBondParameters())]
    for k in range(f.getNumBonds()):
        i, j, v = f.getBondParameters(k); v = dict(zip(pn, v)); lj14[frozenset((i, j))] = (v["sigma"], v["epsilon"])
for k in range(nb.getNumExceptions()):
    i, j, qq, sg, ep = nb.getExceptionParameters(k); qq, sg, ep = qq._value + xoff.get(k, 0.0), sg._value, ep._value
    if frozenset((i, j)) in lj14:
        assert ep == 0; sg, ep = lj14.pop(frozenset((i, j)))
    new.addException(i, j, qq, sg, ep)
assert not lj14
for f in a.getForces():
    if isinstance(f, (mm.HarmonicBondForce, mm.HarmonicAngleForce, mm.PeriodicTorsionForce, mm.CMMotionRemover)):
        s.addForce(mm.XmlSerializer.clone(f))
s.addForce(new)
cons = [a.getConstraintParameters(k) for k in range(a.getNumConstraints())]
[s.addConstraint(*c) for c in cons]


def ef(sy, glob=()):
    c = mm.Context(sy, mm.VerletIntegrator(1e-3), mm.Platform.getPlatformByName("CPU")); c.setPositions(X)
    for k in glob:
        c.setParameter(k, 1.0)
    st = c.getState(getEnergy=True, getForces=True)
    return st.getPotentialEnergy()._value, np.asarray(st.getForces(asNumpy=True)._value)


# 对照:两边都关掉长程色散修正(炼金术体系对配体另有自己的修正项)
t = mm.XmlSerializer.clone(s); [f.setUseDispersionCorrection(False) for f in t.getForces() if isinstance(f, mm.NonbondedForce)]
nb.setUseDispersionCorrection(False); [f.setUseLongRangeCorrection(False) for f in cust]
e0, f0 = ef(a, ("lambda_electrostatics", "lambda_sterics")); e1, f1 = ef(t); d = np.abs(f1 - f0).max()
print(f"rebuilt System vs the alchemical one at lambda = 1: energy {e1:.3f} / {e0:.3f} kJ/mol (difference {e1 - e0:+.1e}), largest force difference {d:.1e} of {np.abs(f0).max():.0f} kJ/mol/nm")
# 元素:HMR 把每个 H 加到 3 amu、从所连重原子扣掉;先还原再认
heavy = {}
bonds = [tuple(c[:2]) for c in cons if c[0] in lig] + [tuple(f.getBondParameters(k)[:2]) for f in s.getForces() if isinstance(f, mm.HarmonicBondForce) for k in range(f.getNumBonds())]
assert not [b for b in bonds if (b[0] in lig) != (b[1] in lig)], "a covalent bond crosses the ligand"
mass = lambda i: a.getParticleMass(i)._value  # noqa: E731
isH = {i for i in LIG if abs(mass(i) - 3.0) < 0.05}; ref = {"C": 12.011, "N": 14.007, "O": 15.999, "Cl": 35.45}; sym = []
for i in LIG:
    if i in isH:
        sym.append("H"); continue
    m = mass(i) + sum((3.0 - 1.008) for b in bonds if i in b and (set(b) - {i}) & isH); el, dm = min(((k, abs(v - m)) for k, v in ref.items()), key=lambda x: x[1]); assert dm < 0.05, (i, m); sym.append(el)
form = {k: sym.count(k) for k in sorted(set(sym))}; print("ligand", form, "charge", round(sum(new.getParticleParameters(i)[0]._value for i in LIG), 4)); assert form == {"C": 14, "Cl": 2, "H": 11, "N": 3, "O": 2}, "not ejm_31"
r = region.check({"n_system": n, "atoms": LIG, "symbols": sym}); json.dump(r, open(f"{H}/models/region.json", "w"))
open(f"{H}/models/system_mm.xml", "w").write(mm.XmlSerializer.serialize(s))
for k in reversed(range(s.getNumConstraints())):
    if set(s.getConstraintParameters(k)[:2]) <= lig:
        s.removeConstraint(k)
open(f"{H}/models/system_ml.xml", "w").write(mm.XmlSerializer.serialize(s))
P = X[LIG]; dist = np.linalg.norm(P[:, None] - P[None], axis=-1); close = np.sort(dist[np.triu_indices(32, 1)])
np.save(f"{H}/models/pos.npy", X); np.save(f"{H}/models/vel.npy", z["velocities_nm_per_ps"]); np.save(f"{H}/models/box.npy", BOX); np.save(f"{H}/models/pos_lig.npy", P)
print(f"{n} atoms; constraints {len(cons)} -> {s.getNumConstraints()} without the ligand's; ligand extent {close[-1]:.3f} nm, shortest distance {close[0]:.3f} nm; pairs within 0.6 nm {int((close < 0.6).sum())} of 496")
