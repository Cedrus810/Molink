import sys, datetime
sys.path.insert(0, "tests/pme")
import numpy as np
from synth import make_synthetic
from hdex.ir.groups import GroupMap
from hdex.pme.oracle_ewald import ewald_cross
from hdex.pme.polarization import elec_block_reference, pme_parameters_in_context
log = lambda *a: print(datetime.datetime.now().strftime("%H:%M:%S"), *a, flush=True)
log("START")
for qp, ql in ((1.0, -1.0), (0.0, 0.0), (1.0, 0.0)):
    for tol in (5e-4, 1e-5, 1e-7):
        s, x, box, ag, excl = make_synthetic(q_p=qp, q_l=ql, tol=tol)
        g = GroupMap(("P", "L", "R"), ag)
        alpha, nx, ny, nz = pme_parameters_in_context(s)
        e_pme, f_pme = elec_block_reference(s, g, "P", "L", x, box)
        q = np.array([s.getForce(0).getParticleParameters(i)[0]._value for i in range(s.getNumParticles())])
        qa = np.where(ag == 0, q, 0); qb = np.where(ag == 1, q, 0)
        e_or, f_or = ewald_cross(x, box, qa, qb, alpha, 20, 1.0, excl)
        e_nb, _ = ewald_cross(x, box, qa, qb, alpha, 20, 1.0, excl, background=False)
        log(f"QP={qp:+.0f} QL={ql:+.0f} tol={tol:.0e} alpha={alpha:.4f} grid={nx},{ny},{nz}  X_pme={e_pme:.8f} X_oracle={e_or:.8f} dE={e_pme-e_or:.2e}  max|dF|={np.abs(f_pme-f_or).max():.2e} (max|F|={np.abs(f_or).max():.2f})  no-background dE={e_pme-e_nb:.4e}  expected bg={-138.93545764438198*np.pi*qa.sum()*qb.sum()/(27*alpha**2):.4e}")
log("END")
