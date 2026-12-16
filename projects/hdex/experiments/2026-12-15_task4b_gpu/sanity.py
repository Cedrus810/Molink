"""Task 4b first GPU check (ala2, P-L): module vs NumPy mirror vs OpenMM Reference polarization identity."""
import sys, time, datetime
sys.path.insert(0, "tests")
import numpy as np, openmm, openmm.unit as u
from conftest import load_ala2
from hdex.ir.channels import ChannelKey as K, ChannelKind as CK
from hdex.ir.decompose import decompose_system
from hdex.ir.groups import GroupMap
from hdex.operators.auxiliary import AuxiliaryState, FeasibleDomain, build_auxiliary_system
from hdex.pme.polarization import elec_block_reference
from hdex.pme.cross_pme import cross_pair_inputs
from hdex.pme.cross_pme_numpy import cross_pme
from hdex.operators.reference import coulomb_constant
log = lambda *a: print(datetime.datetime.now().strftime("%H:%M:%S"), *a, flush=True)
log("START")
ts = load_ala2()
g = GroupMap.from_selections(ts.topology, residues={"P": [0, 2], "L": [1]}, rest="W")
d = decompose_system(ts.system, g)
key = K(CK.ELEC, ("P", "L"))
aux = build_auxiliary_system(ts.system, d, [key], FeasibleDomain([-0.9], [1.0]), cross_pme=True)
log("pinned PME", aux.pme_params)
c = openmm.Context(aux.system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
c.setPeriodicBoxVectors(*ts.box); c.setPositions(ts.positions * u.nanometer)
def ef(groups=-1):
    st = c.getState(getEnergy=True, getForces=True, groups=groups)
    return st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole), st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole/u.nanometer)
aux.set_state(c, AuxiliaryState(0, [0.0]))
e0, f0 = ef()
fg = aux._cross_info[key][2]
em0, fm0 = ef({fg})
log(f"theta=0: module group energy {em0}, max|F| {np.abs(fm0).max()}")
phi = aux.phi(c)[0]
x_ref, f_ref = elec_block_reference(ts.system, g, "P", "L", ts.positions, ts.box, pme_params=aux.pme_params)
a, b, q, excl = cross_pair_inputs(ts.system, g.atom_group, g.index("P"), g.index("L"))
x_np, f_np = cross_pme(ts.positions, ts.box, q, a, b, aux.pme_params[0], aux.pme_params[1:], 0.9, excl, coulomb_constant())
log(f"Phi GPU {phi:.8f}  NumPy {x_np:.8f}  Reference {x_ref:.8f}  GPU-Ref {phi-x_ref:.2e}  NumPy-Ref {x_np-x_ref:.2e}")
aux.set_state(c, AuxiliaryState(1, [-0.5]))
e1, f1 = ef()
em1, fm1 = ef({fg})
log(f"theta=-0.5: dE_total {e1-e0:.6f} expected {-0.5*x_ref:.6f}  module E {em1:.6f}")
log(f"module force vs -0.5*F_ref: max|d| {np.abs(fm1 - (-0.5)*f_ref).max():.3e} (max|F| {np.abs(0.5*f_ref).max():.2f})")
log(f"total force change vs -0.5*F_ref: max|d| {np.abs((f1-f0) - (-0.5)*f_ref).max():.3e}")
log("END")
