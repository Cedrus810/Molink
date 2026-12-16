import sys
sys.path.insert(0, "tests/pme")
import numpy as np, openmm
from synth import make_synthetic
from hdex.ir.groups import GroupMap
from hdex.pme.oracle_ewald import ewald_cross
from hdex.pme.polarization import elec_block_reference, pme_parameters_in_context
s, x, box, ag, excl = make_synthetic(q_p=0, q_l=0, tol=1e-7)
f = s.getForce(0)
# variant: no exceptions at all
s2 = openmm.System(); [s2.addParticle(1.0) for _ in range(s.getNumParticles())]; s2.setDefaultPeriodicBoxVectors(*s.getDefaultPeriodicBoxVectors())
f2 = openmm.NonbondedForce(); f2.setNonbondedMethod(f.PME); f2.setCutoffDistance(1.0); f2.setEwaldErrorTolerance(1e-7); f2.setUseDispersionCorrection(False)
for i in range(f.getNumParticles()): f2.addParticle(*f.getParticleParameters(i))
s2.addForce(f2)
g = GroupMap(("P", "L", "R"), ag)
q = np.array([f.getParticleParameters(i)[0]._value for i in range(s.getNumParticles())])
qa = np.where(ag == 0, q, 0); qb = np.where(ag == 1, q, 0)
for name, sys_, ex in (("with excl", s, excl), ("no excl", s2, [])):
    alpha, *grid = pme_parameters_in_context(sys_)
    e_pme, _ = elec_block_reference(sys_, g, "P", "L", x, box)
    e_or, _ = ewald_cross(x, box, qa, qb, alpha, 20, 1.0, ex)
    print(name, alpha, grid, e_pme, e_or, e_pme - e_or)
# two charges only
s3 = openmm.System(); [s3.addParticle(1.0) for _ in range(2)]; s3.setDefaultPeriodicBoxVectors(*s.getDefaultPeriodicBoxVectors())
f3 = openmm.NonbondedForce(); f3.setNonbondedMethod(f.PME); f3.setCutoffDistance(1.0); f3.setEwaldErrorTolerance(1e-7); f3.setUseDispersionCorrection(False)
f3.addParticle(1.0, 0.3, 0); f3.addParticle(-1.0, 0.3, 0); s3.addForce(f3)
for r in (0.5, 1.2):
    x3 = np.array([[0.2, 0.3, 0.4], [0.2 + r, 0.3, 0.4]])
    g3 = GroupMap(("P", "L"), np.array([0, 1], dtype=np.int32))
    alpha, *grid = pme_parameters_in_context(s3)
    e_pme, _ = elec_block_reference(s3, g3, "P", "L", x3, box)
    e_or, _ = ewald_cross(x3, box, [1, 0], [0, -1], alpha, 20, 1.0, [])
    print("pair r", r, e_pme, e_or, e_pme - e_or)
