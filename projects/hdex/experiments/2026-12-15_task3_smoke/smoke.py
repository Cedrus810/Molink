"""Task 3 smoke: ala2 NVT on CUDA with three theta sets (smoke values chosen by Claude, not physics advice).
5000 steps x 2 fs per set, LangevinMiddle 300 K, 1/ps. Reports energy every 500 steps; Phi on CUDA vs Reference at the end."""
import sys, time, datetime
sys.path.insert(0, "tests"); sys.path.insert(0, "tests/operators")
import numpy as np, openmm, openmm.unit as u
from conftest import load_ala2
from hdex.ir.channels import ChannelKey as K, ChannelKind as CK
from hdex.ir.decompose import decompose_system
from hdex.ir.groups import GroupMap
from hdex.operators.auxiliary import AuxiliaryState, FeasibleDomain, build_auxiliary_system
from test_auxiliary import ALA2_ACTIVE
def log(*a): print(datetime.datetime.now().strftime("%H:%M:%S"), *a, flush=True)
T0 = time.time(); log("START")
ts = load_ala2()
g = GroupMap.from_selections(ts.topology, residues={"P": [0, 2], "L": [1]}, rest="W")
d = decompose_system(ts.system, g)
n = len(build_auxiliary_system(ts.system, d, ALA2_ACTIVE).active)
aux = build_auxiliary_system(ts.system, d, ALA2_ACTIVE, FeasibleDomain(np.full(n, -0.9), np.full(n, 1.0)))
log("active:", ", ".join(map(str, aux.active)))
sets = {
    "A_physical": aux.theta_from(),
    "B": aux.theta_from(elec_scales={"L": 0.8}, values={K(CK.TORSION, ("P", "L")): -0.5, K(CK.LJ_ATTR, ("P", "L")): -0.3}),
    "C": aux.theta_from(elec_scales={"L": 0.9}, values={K(CK.LJ_REP, ("P", "L")): 0.3, K(CK.LJ_ATTR, ("L", "W")): -0.3,
                                                       K(CK.ANGLE, ("L",)): -0.3, K(CK.EXC_LJ, ("P", "L")): -0.3}),
}
plat = openmm.Platform.getPlatformByName("CUDA")
ok = True
for sid, (name, theta) in enumerate(sets.items()):
    integ = openmm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(1234 + sid)
    c = openmm.Context(aux.system, integ, plat, {"Precision": "mixed"})
    c.setPeriodicBoxVectors(*[openmm.Vec3(*r) for r in ts.box]); c.setPositions(ts.positions * u.nanometer)
    aux.set_state(c, AuxiliaryState(sid, theta))
    c.applyConstraints(1e-6); c.setVelocitiesToTemperature(300 * u.kelvin, 99 + sid)
    t = time.time(); es = []
    for blk in range(10):
        integ.step(500)
        st = c.getState(getEnergy=True)
        epot = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        ekin = st.getKineticEnergy().value_in_unit(u.kilojoule_per_mole)
        es.append(epot)
        if not np.isfinite(epot): ok = False
        log(f"{name} step {(blk+1)*500:5d} Epot {epot:12.3f} Ekin {ekin:9.3f}")
    dt = time.time() - t
    log(f"{name}: 5000 steps in {dt:.1f}s ({5000/dt:.0f} steps/s); Epot last 5 blocks mean {np.mean(es[5:]):.2f} sd {np.std(es[5:]):.2f}")
    phi_cuda = aux.phi(c)
    st = c.getState(getPositions=True)
    x = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
    cr = openmm.Context(aux.system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    cr.setPeriodicBoxVectors(*[openmm.Vec3(*r) for r in ts.box]); cr.setPositions(x * u.nanometer)
    aux.set_state(cr, AuxiliaryState(sid, theta))
    phi_ref = aux.phi(cr)
    for k, a, b in zip(aux.active, phi_cuda, phi_ref):
        log(f"  Phi {str(k):16s} CUDA {a:14.6f} Ref {b:14.6f} diff {a-b: .2e}")
    del c, cr
log("RESULT", "no NaN" if ok else "NaN FOUND")
log("END", f"{time.time()-T0:.1f}s")
