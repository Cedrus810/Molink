import sys
sys.path.insert(0, "tests/pme")
import numpy as np, openmm
from math import erf
from synth import make_synthetic
from hdex.ir.groups import GroupMap
from hdex.pme.oracle_ewald import ewald_cross, COULOMB
from hdex.pme.polarization import elec_block_reference, pme_parameters_in_context
s, x, box, ag, excl = make_synthetic(q_p=0, q_l=0, tol=1e-7)
f = s.getForce(0)
g = GroupMap(("P", "L", "R"), ag)
q = np.array([f.getParticleParameters(i)[0]._value for i in range(s.getNumParticles())])
qa = np.where(ag == 0, q, 0); qb = np.where(ag == 1, q, 0)
alpha, *grid = pme_parameters_in_context(s)
e_or, _ = ewald_cross(x, box, qa, qb, alpha, 20, 1.0, excl)
# correction if excluded pairs used raw (unwrapped) distance instead of minimum image
corr = 0
for i, j in excl:
    if ag[i] == 0 and ag[j] == 1 or ag[i] == 1 and ag[j] == 0:
        d = x[j] - x[i]; dm = d - 3.0 * np.round(d / 3.0)
        r, rm = np.linalg.norm(d), np.linalg.norm(dm)
        corr += -COULOMB * q[i] * q[j] * (erf(alpha * r) / r - erf(alpha * rm) / rm)
        print(i, j, "r", r, "min-image r", rm)
for per in (False, True):
    f.setExceptionsUsePeriodicBoundaryConditions(per)
    e_pme, _ = elec_block_reference(s, g, "P", "L", x, box)
    print("exceptionsUsePeriodic", per, "pme-oracle", e_pme - e_or, " oracle(raw distance) diff", e_pme - (e_or + corr))
