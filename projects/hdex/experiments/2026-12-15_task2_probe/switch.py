import sys
sys.path.insert(0, "tests")
import numpy as np, openmm, openmm.unit as u
from conftest import load_ala2
from hdex.ir.groups import GroupMap
from hdex.ir.decompose import decompose_system
from hdex.operators.reference import ReferenceChannelEvaluator, original_energy_forces
from hdex.pme.polarization import find_nonbonded
ts = load_ala2()
for disp in (False, True):
    s = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(ts.system))
    nb = find_nonbonded(s)[1]
    nb.setUseSwitchingFunction(True); nb.setSwitchingDistance(0.75)
    nb.setUseDispersionCorrection(disp)
    g = GroupMap.from_selections(ts.topology, residues={"P": [0, 2], "L": [1]}, rest="W")
    d = decompose_system(s, g)
    cv = ReferenceChannelEvaluator(s, d).evaluate(ts.positions, ts.box)
    e0, f0 = original_energy_forces(s, ts.positions, ts.box)
    print("disp", disp, "dE", cv.total_energy() - e0, "dF", np.abs(cv.total_forces() - f0).max())
