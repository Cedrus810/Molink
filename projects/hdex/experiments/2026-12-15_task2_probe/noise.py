"""Measure Task 2 noise (channel sum vs original) and defect-(b) signal on ala2 / DHFR / PTP1B. Reference platform."""
import sys, time, datetime
sys.path.insert(0, "tests")
import numpy as np
from conftest import load_ala2, load_dhfr, load_ptp1b, ptp1b_pocket_residues, water_ion_atoms
from hdex.ir.groups import GroupMap
from hdex.ir.decompose import decompose_system
from hdex.operators.reference import ReferenceChannelEvaluator, original_energy_forces
from hdex.pme.polarization import elec_block_reference
from hdex.ir.channels import ChannelKey, ChannelKind

def log(*a):
    print(datetime.datetime.now().strftime("%H:%M:%S"), *a, flush=True)

T0 = time.time()
log("START")
which = sys.argv[1:] or ["ala2", "dhfr", "ptp1b"]
for name in which:
    t = time.time()
    if name == "ala2":
        ts = load_ala2(); g = GroupMap.from_selections(ts.topology, residues={"P": [0, 2], "L": [1]}, rest="W")
    elif name == "dhfr":
        ts = load_dhfr(); g = GroupMap.from_selections(ts.topology, residues={"P": [10, 11, 12, 40, 41, 90], "L": [26, 27]}, selections={"W": water_ion_atoms(ts.topology)})
    else:
        ts = load_ptp1b(); g = GroupMap.from_selections(ts.topology, residues={"P": ptp1b_pocket_residues()}, selections={"W": water_ion_atoms(ts.topology)})
    log(name, "load", f"{time.time()-t:.1f}s", "groups", g.names)
    d = decompose_system(ts.system, g)
    t = time.time(); ev = ReferenceChannelEvaluator(ts.system, d); log(name, "build evaluator", f"{time.time()-t:.1f}s")
    t = time.time(); cv = ev.evaluate(ts.positions, ts.box); log(name, "evaluate", f"{time.time()-t:.1f}s", "channels", len(cv.registry))
    t = time.time(); E0, F0 = original_energy_forces(ts.system, ts.positions, ts.box); log(name, "original", f"{time.time()-t:.1f}s")
    scaleE = np.abs(cv.energy).sum(); scaleF = np.abs(F0).max()
    dE = cv.total_energy() - E0; dF = np.abs(cv.total_forces() - F0).max()
    log(name, f"E0={E0:.6f} dE={dE:.3e} rel(sum|E_ch|)={abs(dE)/scaleE:.3e} max|dF|={dF:.3e} rel(max|F|)={dF/scaleF:.3e}")
    # defect (b): one cross block with a different PME grid
    a, b = g.names[0], g.names[1]
    alpha, nx, ny, nz = ev.pme_params
    e_bad, _ = elec_block_reference(ts.system, g, a, b, ts.positions, ts.box, pme_params=(alpha, nx + 4, ny + 4, nz + 4))
    e_ok = cv.of(ChannelKey(ChannelKind.ELEC, (a, b)))[0]
    log(name, f"defect(b) grid+4 on ELEC[{a},{b}]: dE={e_bad-e_ok:.3e}")
log("END", f"{time.time()-T0:.1f}s")
