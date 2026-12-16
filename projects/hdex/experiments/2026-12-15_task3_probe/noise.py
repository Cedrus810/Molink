"""Task 3 noise: theta=0 vs original, single-channel change vs reference, rank-1 vs scaled charges (ala2, Reference)."""
import sys, datetime
sys.path.insert(0, "tests"); sys.path.insert(0, "tests/operators")
import numpy as np, openmm, openmm.unit as u
from conftest import load_ala2
from test_auxiliary import ala2_setup, ctx, ef, K, CK
from hdex.operators.auxiliary import AuxiliaryState
from hdex.operators.reference import ReferenceChannelEvaluator, original_energy_forces
from hdex.pme.polarization import find_nonbonded
log = lambda *a: print(datetime.datetime.now().strftime("%H:%M:%S"), *a, flush=True)
log("START")
ts = load_ala2(); g, d, aux = ala2_setup(ts)
c = ctx(aux.system, ts.positions, ts.box)
aux.set_state(c, AuxiliaryState(0, np.zeros(len(aux.active))))
e, f = ef(c); e0, f0 = original_energy_forces(ts.system, ts.positions, ts.box)
log(f"theta=0: |dE|/|E0| = {abs(e-e0)/abs(e0):.3e}  max|dF|/max|F0| = {np.abs(f-f0).max()/np.abs(f0).max():.3e}")
phi = aux.phi(c)
cv = ReferenceChannelEvaluator(ts.system, d, channels=aux.active).evaluate(ts.positions, ts.box)
ref = np.array([cv.of(k)[0] for k in aux.active])
log(f"phi vs reference: max |d| = {np.abs(phi-ref).max():.3e}, max rel = {np.max(np.abs(phi-ref)/np.maximum(np.abs(ref),1e-300)):.3e}")
key = K(CK.TORSION, ("P", "L"))
aux.set_state(c, AuxiliaryState(1, aux.theta_from(values={key: -0.5}))); e1, _ = ef(c)
log(f"single channel: |(E1-E0) + 0.5 ref| / |E0| = {abs((e1-e)+0.5*cv.of(key)[0])/abs(e):.3e}")
s_l = 0.8
aux.set_state(c, AuxiliaryState(2, aux.theta_from(elec_scales={"L": s_l}))); ea, fa = ef(c)
sys2 = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(ts.system)); nb = find_nonbonded(sys2)[1]
inl = g.atom_group == g.index("L")
for i in np.flatnonzero(inl):
    q, sg, ep = nb.getParticleParameters(int(i)); nb.setParticleParameters(int(i), q*s_l, sg, ep)
for i in range(nb.getNumExceptions()):
    p1, p2, qq, sg, ep = nb.getExceptionParameters(i); nb.setExceptionParameters(i, p1, p2, qq*(s_l**(int(inl[p1])+int(inl[p2]))), sg, ep)
ed, fd = original_energy_forces(sys2, ts.positions, ts.box)
log(f"rank-1 vs scaled charges: |dE|/|E| = {abs(ea-ed)/abs(ed):.3e}  max|dF|/max|F| = {np.abs(fa-fd).max()/np.abs(fd).max():.3e}")
lin = e0 + aux.theta_from(elec_scales={"L": s_l}) @ ref
log(f"linear family vs scaled charges: |dE|/|E| = {abs(lin-ed)/abs(ed):.3e}")
log("END")
