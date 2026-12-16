"""Cross-PME per-step overhead on 181 (2080 Ti, mixed). Smoke-level numbers; 2080 Ti timings cannot veto (plan).
Per system: plain System (same pinned PME params) vs aux with one Cross-PME block at theta = -0.5.
LangevinMiddle 2 fs, 300 K; 200 warm-up steps, then 3 reps x 5000 steps, synchronised by getState at the end."""
import sys, time, datetime
sys.path.insert(0, "tests")
import numpy as np, openmm, openmm.unit as u
from conftest import load_dhfr, load_ptp1b, water_ion_atoms
from hdex.ir.channels import ChannelKey as K, ChannelKind as CK
from hdex.ir.decompose import decompose_system
from hdex.ir.groups import GroupMap
from hdex.operators.auxiliary import AuxiliaryState, FeasibleDomain, build_auxiliary_system
log = lambda *a: print(datetime.datetime.now().strftime("%H:%M:%S"), *a, flush=True)
T0 = time.time(); log("START")
key = K(CK.ELEC, ("P", "L"))
cases = {
    "dhfr": (load_dhfr, {"P": [10, 11, 12, 40, 41], "L": [13, 14, 39, 42]}),
    # PTP1B: P = WPD loop P180-G183 (topology 178-181), L = P-loop C215-R221 (topology 213-219)
    "ptp1b": (load_ptp1b, {"P": [178, 179, 180, 181], "L": list(range(213, 220))}),
}
for name, (loader, res) in cases.items():
    ts = loader()
    g = GroupMap.from_selections(ts.topology, residues=res, selections={"W": water_ion_atoms(ts.topology)})
    d = decompose_system(ts.system, g)
    aux = build_auxiliary_system(ts.system, d, [key], FeasibleDomain([-0.9], [1.0]), cross_pme=True)
    plain = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(ts.system))
    [f for f in plain.getForces() if isinstance(f, openmm.NonbondedForce)][0].setPMEParameters(*aux.pme_params)
    log(f"{name}: {ts.system.getNumParticles()} atoms, |P|={g.atoms('P').size} |L|={g.atoms('L').size}, PME {aux.pme_params}")
    res_ms = {}
    for label, system, theta in (("plain", plain, None), ("cross", aux.system, -0.5)):
        integ = openmm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        c = openmm.Context(system, integ, openmm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
        c.setPeriodicBoxVectors(*ts.box); c.setPositions(ts.positions * u.nanometer)
        if theta is not None: aux.set_state(c, AuxiliaryState(0, [theta]))
        c.setVelocitiesToTemperature(300 * u.kelvin, 1)
        integ.step(200); c.getState(getEnergy=True)
        reps = []
        for _ in range(3):
            t = time.perf_counter(); integ.step(5000); e = c.getState(getEnergy=True).getPotentialEnergy()._value
            reps.append((time.perf_counter() - t) / 5000 * 1e3)
            assert np.isfinite(e)
        res_ms[label] = reps
        log(f"  {label}: ms/step {', '.join(f'{v:.4f}' for v in reps)}")
        del c
    p, x = np.median(res_ms["plain"]), np.median(res_ms["cross"])
    log(f"  {name}: median plain {p:.4f} ms/step, cross {x:.4f} ms/step, overhead {x-p:+.4f} ms/step ({(x-p)/p*100:+.1f}%)")
log("END", f"{time.time()-T0:.1f}s")
