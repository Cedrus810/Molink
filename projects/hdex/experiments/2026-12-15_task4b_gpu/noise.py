"""Task 4b noise and defect signals: GPU module (mixed, 2080 Ti) vs Reference polarization identity, same PME params.
ala2 (P = ACE+NME, L = ALA) and DHFR (P = res 10-12,40-41, L = res 13-14,39,42), 3 frames each; defects 1-4."""
import sys, datetime
sys.path.insert(0, "tests")
import numpy as np, openmm, openmm.unit as u
from conftest import load_ala2, load_dhfr, water_ion_atoms
from hdex.ir.channels import ChannelKey as K, ChannelKind as CK
from hdex.ir.decompose import decompose_system
from hdex.ir.groups import GroupMap
from hdex.operators.auxiliary import AuxiliaryState, FeasibleDomain, build_auxiliary_system
from hdex.pme.polarization import elec_block_reference
log = lambda *a: print(datetime.datetime.now().strftime("%H:%M:%S"), *a, flush=True)
log("START")
key = K(CK.ELEC, ("P", "L"))
def setup(name):
    if name == "ala2":
        ts = load_ala2(); g = GroupMap.from_selections(ts.topology, residues={"P": [0, 2], "L": [1]}, rest="W")
    else:
        ts = load_dhfr(); g = GroupMap.from_selections(ts.topology, residues={"P": [10, 11, 12, 40, 41], "L": [13, 14, 39, 42]}, selections={"W": water_ion_atoms(ts.topology)})
    return ts, g, decompose_system(ts.system, g)
def gpu_x(aux, ts, x, theta=-0.5):
    c = openmm.Context(aux.system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    c.setPeriodicBoxVectors(*ts.box); c.setPositions(x * u.nanometer)
    aux.set_state(c, AuxiliaryState(0, [theta]))
    phi = aux.phi(c)[0]
    st = c.getState(getEnergy=True, getForces=True, groups={aux._cross_info[key][2]})
    f = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer) / theta
    return phi, np.asarray(f)
for name in ("ala2", "dhfr"):
    ts, g, d = setup(name)
    aux = build_auxiliary_system(ts.system, d, [key], FeasibleDomain([-0.9], [1.0]), cross_pme=True)
    rng = np.random.default_rng(0)
    for fr in range(3):
        x = ts.positions + (rng.normal(0, 0.003, ts.positions.shape) if fr else 0.0)
        xr, fref = elec_block_reference(ts.system, g, "P", "L", x, ts.box, pme_params=aux.pme_params)
        phi, f = gpu_x(aux, ts, x)
        log(f"{name} frame {fr}: X_ref {xr:.6f}  |dPhi| {abs(phi-xr):.2e} (rel {abs(phi-xr)/abs(xr):.1e})  max|dF| {np.abs(f-fref).max():.2e}  max|F| {np.abs(fref).max():.2f} (rel {np.abs(f-fref).max()/np.abs(fref).max():.1e})")
    xr, fref = elec_block_reference(ts.system, g, "P", "L", ts.positions, ts.box, pme_params=aux.pme_params)
    for defect in (1, 2, 3, 4):
        auxd = build_auxiliary_system(ts.system, d, [key], FeasibleDomain([-0.9], [1.0]), cross_pme=True, _cross_defect=defect)
        phi, f = gpu_x(auxd, ts, ts.positions)
        log(f"{name} defect {defect}: |dPhi| {abs(phi-xr):.2e}  max|dF| {np.abs(f-fref).max():.2e}")
log("END")
