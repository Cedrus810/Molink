import sys, time
sys.path.insert(0, "tests")
from conftest import load_ala2
from hdex.ir.groups import GroupMap
from hdex.ir.decompose import decompose_system
from hdex.operators.reference import ReferenceChannelEvaluator, original_energy_forces
import numpy as np
t0=time.time()
ts=load_ala2()
g=GroupMap.from_selections(ts.topology, residues={"P":[0,2],"L":[1]}, rest="W")
d=decompose_system(ts.system,g)
ev=ReferenceChannelEvaluator(ts.system,d)
cv=ev.evaluate(ts.positions, ts.box)
E0,F0=original_energy_forces(ts.system, ts.positions, ts.box)
print("pme", ev.pme_params)
for k,e in zip(cv.registry.keys, cv.energy): print(f"{str(k):20s} {e: .10f}")
print("sum", cv.total_energy(), "orig", E0, "diff", cv.total_energy()-E0)
print("max|dF|", np.abs(cv.total_forces()-F0).max(), "max|F|", np.abs(F0).max())
print("time", time.time()-t0)
