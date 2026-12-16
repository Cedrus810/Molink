"""Which side is noisy on CUDA: cached Delta or the four-total-energy Delta? Final coordinates of the cross smoke
are not saved, so: equilibrate 4 replicas briefly on CUDA (same states), then compare on identical coordinates
Delta_direct(CUDA mixed), Delta_cached(CUDA), Delta_direct(Reference host path), Delta_cached(Reference)."""
import sys
sys.path.insert(0, "tests"); sys.path.insert(0, "tests/replica")
import numpy as np, openmm, openmm.unit as u
from conftest import load_ala2
from test_cross_exchange import cross_aux, cross_graph, T
from hdex.replica.runner import ReplicaRunner, SerialExecutor, KB
from hdex.replica.exchange import log_acceptance
ts = load_ala2(); aux = cross_aux(ts); graph = cross_graph(aux); beta = 1 / (KB * T)
r = ReplicaRunner(aux, graph, 500, T, "CUDA", SerialExecutor(), seed=2027, positions_nm=ts.positions, box_nm=ts.box,
                  platform_properties={"Precision": "mixed"})
r.run(20)
xs = [c.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer) for c in r.contexts]
rep_in = {int(s): rr for rr, s in enumerate(r.state_of_replica)}
for plat, props in (("CUDA", {"Precision": "mixed"}), ("CUDA", {"Precision": "double"}), ("Reference", {})):
    c = openmm.Context(aux.system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName(plat), props)
    c.setPeriodicBoxVectors(*ts.box)
    def U(s, x):
        c.setPositions(x * u.nanometer); aux.set_state(c, graph.states[s]); return c.getState(getEnergy=True).getPotentialEnergy()._value
    def phi(x):
        c.setPositions(x * u.nanometer); return aux.phi(c)
    for i, j in graph.edges:
        xi, xj = xs[rep_in[i]], xs[rep_in[j]]
        d = beta * (U(i, xj) + U(j, xi) - U(i, xi) - U(j, xj))
        ca = log_acceptance(graph.states[i].theta, graph.states[j].theta, phi(xi), phi(xj), beta)
        print(f"{plat:9s} {props.get('Precision',''):6s} edge ({i},{j}): direct {d: .6f}  cached {ca: .6f}  diff {ca-d: .2e}")
