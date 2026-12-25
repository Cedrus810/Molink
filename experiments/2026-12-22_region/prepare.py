"""显式水里的丙氨酸二肽(openmmtools 的 prmtop,PME 0.9 nm,rigid water,不约束二肽的键):system.xml、坐标、区域文件(22 个原子)、单独 22 个原子的坐标。"""
import json, os, sys
import numpy as np, openmm as mm
from openmm import app, unit as u
from molink.jaxmlp import region
H = os.path.dirname(os.path.abspath(__file__)); d = sys.argv[1]
prm = app.AmberPrmtopFile(f"{d}/alanine-dipeptide.prmtop"); crd = app.AmberInpcrdFile(f"{d}/alanine-dipeptide.crd")
box = crd.boxVectors
if box is not None:
    prm.topology.setPeriodicBoxVectors(box)
s = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=None, rigidWater=True, removeCMMotion=False)
if box is not None:
    s.setDefaultPeriodicBoxVectors(*box)
pep = [a.index for a in prm.topology.atoms() if a.residue.name in ("ACE", "ALA", "NME")]
# 能量极小化(CPU 平台),消掉初始的坏接触
c = mm.Context(s, mm.VerletIntegrator(1e-3), mm.Platform.getPlatformByName("CPU")); c.setPositions(crd.positions)
mm.LocalEnergyMinimizer.minimize(c, 10.0, 200)
x = np.asarray(c.getState(getPositions=True).getPositions(asNumpy=True)._value)
open(f"{H}/models/system.xml", "w").write(mm.XmlSerializer.serialize(s))
np.save(f"{H}/models/pos.npy", x); np.save(f"{H}/models/box.npy", np.array([list(v._value) for v in s.getDefaultPeriodicBoxVectors()]))
r = region.write(f"{H}/models/region.json", prm.topology, pep)
np.save(f"{H}/models/pos22.npy", x[pep])
ext = np.linalg.norm(x[pep][:, None] - x[pep][None], axis=-1).max()
print(s.getNumParticles(), "particles;", len(pep), "in the region", "".join(r["symbols"]), f"largest distance inside {ext:.3f} nm; box", np.diag(np.load(f"{H}/models/box.npy")).round(3))
