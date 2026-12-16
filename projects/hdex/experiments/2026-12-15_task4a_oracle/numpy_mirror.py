"""Task 4b step 1: NumPy mirror of the GPU module vs OpenMM Reference polarization identity (same PME parameters)."""
import sys, time, datetime
sys.path.insert(0, "tests"); sys.path.insert(0, "tests/pme")
import numpy as np, openmm
from conftest import load_ala2, load_dhfr, water_ion_atoms
from synth import make_synthetic
from hdex.ir.groups import GroupMap
from hdex.pme.cross_pme_numpy import cross_pme, bspline_moduli
from hdex.pme.polarization import elec_block_reference, pme_parameters_in_context, group_charges, find_nonbonded
from hdex.pme.oracle_ewald import COULOMB
log = lambda *a: print(datetime.datetime.now().strftime("%H:%M:%S"), *a, flush=True)
log("START")
print("moduli n=8", bspline_moduli(8))
def run(name, system, g, a, b, x, box):
    alpha, nx, ny, nz = pme_parameters_in_context(system)
    nb = find_nonbonded(system)[1]
    qs = group_charges(system, g)
    q = sum(qs.values())
    ia, ib = g.atoms(a), g.atoms(b)
    sa, sb = set(ia.tolist()), set(ib.tolist())
    excl = []
    for i in range(nb.getNumExceptions()):
        p1, p2, *_ = nb.getExceptionParameters(i)
        if (p1 in sa and p2 in sb) or (p1 in sb and p2 in sa):
            excl.append((p1, p2))
    rc = nb.getCutoffDistance()._value
    t = time.time(); e_np, f_np = cross_pme(x, box, q, ia, ib, alpha, (nx, ny, nz), rc, excl, COULOMB); t1 = time.time() - t
    e_ref, f_ref = elec_block_reference(system, g, a, b, x, box)
    log(f"{name} {a}-{b}: grid {nx},{ny},{nz} excluded {len(excl)}  X_numpy {e_np:.10f}  X_ref {e_ref:.10f}  dE {e_np-e_ref:.2e}  max|dF| {np.abs(f_np-f_ref).max():.2e} (max|F| {np.abs(f_ref).max():.1f})  numpy {t1:.1f}s")
s, x, box, ag, excl = make_synthetic(q_p=1, q_l=-1, tol=5e-4)
run("synthetic(excl raw-dist)", s, GroupMap(("P", "L", "R"), ag), "P", "L", x, box)
s.getForce(0).setExceptionsUsePeriodicBoundaryConditions(True)
run("synthetic(excl periodic)", s, GroupMap(("P", "L", "R"), ag), "P", "L", x, box)
ts = load_ala2()
g = GroupMap.from_selections(ts.topology, residues={"P": [0, 2], "L": [1]}, rest="W")
run("ala2", ts.system, g, "P", "L", ts.positions, ts.box)
run("ala2", ts.system, g, "L", "W", ts.positions, ts.box)
ts = load_dhfr()
g = GroupMap.from_selections(ts.topology, residues={"P": [10, 11, 12, 40, 41, 90], "L": [26, 27]}, selections={"W": water_ion_atoms(ts.topology)})
run("dhfr", ts.system, g, "P", "L", ts.positions, ts.box)
log("END")
