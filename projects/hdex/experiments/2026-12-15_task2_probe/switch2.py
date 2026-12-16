import sys
sys.path.insert(0, "tests")
import numpy as np, openmm, openmm.unit as u
from conftest import load_ala2
from hdex.ir.groups import GroupMap
from hdex.operators.reference import dispersion_by_group_pair
from hdex.pme.polarization import find_nonbonded
ts = load_ala2()
g = GroupMap.from_selections(ts.topology, residues={"P": [0, 2], "L": [1]}, rest="W")
plat = openmm.Platform.getPlatformByName("Reference")
for rs in (None, 0.3, 0.5, 0.6, 0.75, 0.85, 0.89):
    s = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(ts.system))
    nb = find_nonbonded(s)[1]
    for i in range(nb.getNumParticles()):
        q, sg, ep = nb.getParticleParameters(i); nb.setParticleParameters(i, 0, sg, ep)
    for i in range(nb.getNumExceptions()):
        a, b, *_ = nb.getExceptionParameters(i); nb.setExceptionParameters(i, a, b, 0, 1, 0)
    if rs: nb.setUseSwitchingFunction(True); nb.setSwitchingDistance(rs)
    es = []
    for disp in (True, False):
        nb.setUseDispersionCorrection(disp)
        c = openmm.Context(s, openmm.VerletIntegrator(0.001), plat)
        c.setPeriodicBoxVectors(*ts.box); c.setPositions(ts.positions)
        es.append(c.getState(getEnergy=True, groups={0}).getPotentialEnergy()._value)
    ours = sum(dispersion_by_group_pair(s, g, ts.box).values()) if True else 0
    nb.setUseDispersionCorrection(True)
    ours = sum(dispersion_by_group_pair(s, g, ts.box).values())
    om = es[0] - es[1]
    print(f"rs={rs} openmm={om:.12f} ours={ours:.12f} diff={ours-om:.3e} rel={(ours-om)/om:.3e}")
