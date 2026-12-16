"""nsys target: DHFR with one Cross-PME block (theta = -0.5), 500 warm-up + 2000 profiled steps (cudaProfilerApi range)."""
import sys, ctypes
sys.path.insert(0, "tests")
import openmm, openmm.unit as u
from conftest import load_dhfr, water_ion_atoms
from hdex.ir.channels import ChannelKey as K, ChannelKind as CK
from hdex.ir.decompose import decompose_system
from hdex.ir.groups import GroupMap
from hdex.operators.auxiliary import AuxiliaryState, FeasibleDomain, build_auxiliary_system
ts = load_dhfr()
g = GroupMap.from_selections(ts.topology, residues={"P": [10, 11, 12, 40, 41], "L": [13, 14, 39, 42]}, selections={"W": water_ion_atoms(ts.topology)})
d = decompose_system(ts.system, g); key = K(CK.ELEC, ("P", "L"))
aux = build_auxiliary_system(ts.system, d, [key], FeasibleDomain([-0.9], [1.0]), cross_pme=True)
integ = openmm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
c = openmm.Context(aux.system, integ, openmm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
c.setPeriodicBoxVectors(*ts.box); c.setPositions(ts.positions * u.nanometer)
aux.set_state(c, AuxiliaryState(0, [-0.5])); c.setVelocitiesToTemperature(300 * u.kelvin, 1)
integ.step(500); c.getState(getEnergy=True)
cudart = ctypes.CDLL("libcudart.so.12")
cudart.cudaProfilerStart(); integ.step(2000); c.getState(getEnergy=True); cudart.cudaProfilerStop()
print("done")
