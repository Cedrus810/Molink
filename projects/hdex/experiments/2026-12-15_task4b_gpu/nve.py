"""Task 4b: DHFR NVE drift with and without Cross-PME (theta = -0.5 on ELEC[P,L]); report only (plan: no gate).
Verlet 1 fs, HBonds + rigid water, CUDA mixed, 2080 Ti (181). 5000 steps each, energy every 100 steps."""
import sys, time, datetime
sys.path.insert(0, "tests")
import numpy as np, openmm, openmm.unit as u
from conftest import load_dhfr, water_ion_atoms
from hdex.ir.channels import ChannelKey as K, ChannelKind as CK
from hdex.ir.decompose import decompose_system
from hdex.ir.groups import GroupMap
from hdex.operators.auxiliary import AuxiliaryState, FeasibleDomain, build_auxiliary_system
log = lambda *a: print(datetime.datetime.now().strftime("%H:%M:%S"), *a, flush=True)
T0 = time.time(); log("START")
ts = load_dhfr()
g = GroupMap.from_selections(ts.topology, residues={"P": [10, 11, 12, 40, 41], "L": [13, 14, 39, 42]}, selections={"W": water_ion_atoms(ts.topology)})
d = decompose_system(ts.system, g); key = K(CK.ELEC, ("P", "L"))
aux = build_auxiliary_system(ts.system, d, [key], FeasibleDomain([-0.9], [1.0]), cross_pme=True)
plain = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(ts.system))
[f for f in plain.getForces() if isinstance(f, openmm.NonbondedForce)][0].setPMEParameters(*aux.pme_params)
ndof = 3 * ts.system.getNumParticles() - ts.system.getNumConstraints() - 3
for name, system, theta in (("plain", plain, None), ("cross_pme_theta-0.5", aux.system, -0.5)):
    integ = openmm.VerletIntegrator(0.001 * u.picoseconds)
    c = openmm.Context(system, integ, openmm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    c.setPeriodicBoxVectors(*ts.box); c.setPositions(ts.positions * u.nanometer)
    if theta is not None: aux.set_state(c, AuxiliaryState(0, [theta]))
    c.applyConstraints(1e-8); c.setVelocitiesToTemperature(300 * u.kelvin, 7); c.applyVelocityConstraints(1e-8)
    integ.step(200)  # settle
    es, ts_ = [], []
    t = time.time()
    for blk in range(50):
        integ.step(100)
        st = c.getState(getEnergy=True)
        es.append((st.getPotentialEnergy() + st.getKineticEnergy()).value_in_unit(u.kilojoule_per_mole))
    wall = time.time() - t
    es = np.array(es); tt = np.arange(1, 51) * 0.1  # ps
    slope = np.polyfit(tt, es, 1)[0]
    log(f"{name}: 5000 steps {wall:.1f}s ({wall/5000*1e3:.3f} ms/step incl. 50 energy reads); E_tot start {es[0]:.2f} end {es[-1]:.2f}; "
        f"drift {slope:.3f} kJ/mol/ps = {slope*1000/ndof*2/0.0083145:.3e} K/ns equiv per dof; sd {es.std():.3f}")
    del c
log("END", f"{time.time()-T0:.1f}s")
