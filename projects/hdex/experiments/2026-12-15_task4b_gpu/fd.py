"""GPU module finite difference (ala2 P-L): module energy (probe readout) along random directions on P and L atoms."""
import sys
sys.path.insert(0, "tests")
import numpy as np, openmm, openmm.unit as u
from conftest import load_ala2
from hdex.ir.channels import ChannelKey as K, ChannelKind as CK
from hdex.ir.decompose import decompose_system
from hdex.ir.groups import GroupMap
from hdex.operators.auxiliary import AuxiliaryState, FeasibleDomain, build_auxiliary_system
ts = load_ala2(); g = GroupMap.from_selections(ts.topology, residues={"P": [0, 2], "L": [1]}, rest="W")
d = decompose_system(ts.system, g); key = K(CK.ELEC, ("P", "L"))
aux = build_auxiliary_system(ts.system, d, [key], FeasibleDomain([-0.9], [1.0]), cross_pme=True)
c = openmm.Context(aux.system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
c.setPeriodicBoxVectors(*ts.box); c.setPositions(ts.positions * u.nanometer)
aux.set_state(c, AuxiliaryState(0, [1.0]))
fg = aux._cross_info[key][2]
F = c.getState(getForces=True, groups={fg}).getForces(asNumpy=True)._value
pl = np.concatenate([g.atoms("P"), g.atoms("L")])
rng = np.random.default_rng(3)
for h in (1e-2, 3e-3, 1e-3, 3e-4):
    errs = []
    for _ in range(4):
        v = np.zeros_like(ts.positions); v[pl] = rng.normal(size=(pl.size, 3)); v /= np.linalg.norm(v)
        es = []
        for sgn in (1, -1):
            c.setPositions((ts.positions + sgn * h * v) * u.nanometer)
            es.append(aux.phi(c)[0])
        fd = -(es[0] - es[1]) / (2 * h); an = float(np.sum(F * v))
        errs.append(abs(fd - an))
    print(f"h {h:.0e}: |FD - analytic| max {max(errs):.2e} (|F.v| ~ {abs(an):.1f})")
