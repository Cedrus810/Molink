import sys, time
sys.path.insert(0, "tests")
import numpy as np
from conftest import load_dhfr, water_ion_atoms
from hdex.ir.groups import GroupMap
from hdex.ir.decompose import decompose_system
from hdex.operators import reference as R
ts = load_dhfr(); g = GroupMap.from_selections(ts.topology, residues={"P": [10, 11, 12, 40, 41, 90], "L": [26, 27]}, selections={"W": water_ion_atoms(ts.topology)})
d = decompose_system(ts.system, g)
ev = R.ReferenceChannelEvaluator(ts.system, d)
ev._direct.evaluate  # warm
t=time.time(); n=0
for key, e, f in ev._direct.evaluate(ts.positions, ts.box):
    t1=time.time(); n+=1
    if key.kind.name.startswith("LJ"): print(key, f"{t1-t:.2f}s"); 
    t=t1
ev._elec.set_positions(ts.positions, ts.box)
for gname in g.names:
    t=time.time(); ev._elec.energy_forces(ev._q[gname]); print("elec", gname, f"{time.time()-t:.2f}s")
