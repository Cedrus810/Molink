"""两个区域(TYK2–ejm_31,坐标是纯 MM 平衡 50 ps 后的):
ala = ALA39(两处切键,14 个原子 + 2 个链接 H);vallig = VAL92 + 配体(VAL92 后面是 PRO:三处切键,51 个原子 + 3 个链接 H)。
写 models/<名>.json(区域)、<名>_ml.xml(区域内的 X–H 约束去掉)、pos.npy、vel.npy、<名>_alone.npy(区域原子 + 显式的链接 H)、<名>.symbols。"""
import json

import numpy as np
import openmm as mm
import tyk2

from molink.jaxmlp import region

M = f"{tyk2.H}/models"
s, (X, V) = tyk2.system(), tyk2.coords()
top = tyk2.topology(s)
R = list(top.residues())
q = next([f.getParticleParameters(i)[0]._value for i in range(len(X))] for f in s.getForces() if isinstance(f, mm.NonbondedForce))
np.save(f"{M}/pos.npy", X), np.save(f"{M}/vel.npy", V), np.save(f"{M}/box.npy", tyk2.BOX)
for name, res, more in (("ala", 39, []), ("vallig", 92, tyk2.LIG["atoms"])):
    atoms = region.peptide_atoms(top, [res]) + list(more)
    r = region.write(f"{M}/{name}.json", top, atoms, links=True)
    al, cap = list(top.atoms()), []
    for k in r["links"]:
        u = X[k["outside"]] - X[k["inside"]]
        assert np.linalg.norm(u) < 0.17
        cap.append(X[k["inside"]] + k["distance_nm"] * u / np.linalg.norm(u))
    y = np.vstack([X[atoms], cap])
    np.save(f"{M}/{name}_alone.npy", y)
    open(f"{M}/{name}.symbols", "w").write(",".join(r["symbols"] + ["H"] * len(cap)))
    t = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(s))
    for k in reversed(range(t.getNumConstraints())):
        if set(t.getConstraintParameters(k)[:2]) <= set(atoms):
            t.removeConstraint(k)
    open(f"{M}/{name}_ml.xml", "w").write(mm.XmlSerializer.serialize(t))
    lab = lambda i: f"{al[i].residue.name}{al[i].residue.index}.{al[i].name}"  # noqa: E731
    d = np.linalg.norm(y[:, None] - y[None], axis=-1)[np.triu_indices(len(y), 1)]
    print(f"{name}: {R[res].name}{res}, {len(atoms)} atoms + {len(cap)} link H; MM charge of the region {sum(q[i] for i in atoms):+.3f} e; constraints {s.getNumConstraints()} -> {t.getNumConstraints()}; "
          f"extent {d.max():.3f} nm, shortest distance {d.min():.3f} nm")
    for k in r["links"]:
        print(f"   cut {lab(k['inside'])} | {lab(k['outside'])}, H at {k['distance_nm']} nm")
