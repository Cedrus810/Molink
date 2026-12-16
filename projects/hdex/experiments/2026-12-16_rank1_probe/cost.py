"""Cost of one aux.phi() call with rank-1 electrostatics (probe Contexts), DHFR, CUDA mixed, 181."""
import sys, time
sys.path.insert(0, "tests")
import numpy as np, openmm, openmm.unit as u
from conftest import load_dhfr, water_ion_atoms
from hdex.ir.channels import ChannelKey as K, ChannelKind as CK
from hdex.ir.decompose import decompose_system
from hdex.ir.groups import GroupMap
from hdex.operators.auxiliary import AuxiliaryState, FeasibleDomain, build_auxiliary_system
ts = load_dhfr()
g = GroupMap.from_selections(ts.topology, residues={"P": [10, 11, 12, 40, 41], "L": [13, 14, 39, 42]}, selections={"W": water_ion_atoms(ts.topology)})
d = decompose_system(ts.system, g)
active = [K(CK.ELEC, ("P",)), K(CK.TORSION, ("P",))]
aux0 = build_auxiliary_system(ts.system, d, active); n = len(aux0.active)
aux = build_auxiliary_system(ts.system, d, active, FeasibleDomain(np.full(n, -0.9), np.full(n, 1.0)))
print("active", [str(k) for k in aux.active])
c = openmm.Context(aux.system, openmm.LangevinMiddleIntegrator(300, 1, 0.002), openmm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
c.setPeriodicBoxVectors(*ts.box); c.setPositions(ts.positions * u.nanometer)
aux.set_state(c, AuxiliaryState(0, aux.theta_from(elec_scales={"P": 0.9})))
t = time.perf_counter(); phi0 = aux.phi(c); print(f"first phi (builds probes) {time.perf_counter()-t:.3f}s")
ts_ = []
for _ in range(5):
    c.getIntegrator().step(10)
    t = time.perf_counter(); aux.phi(c); ts_.append(time.perf_counter() - t)
print("phi per call (s):", [f"{x:.3f}" for x in ts_])
t = time.perf_counter(); c.getIntegrator().step(500); c.getState(getEnergy=True); print(f"500 MD steps {time.perf_counter()-t:.3f}s")
