"""Task 5 smoke with an independent Cross-PME channel: ala2 HREX on CUDA (181), states from
tests/replica/test_cross_exchange.py (theta chosen by Claude, smoke only), 500 steps per exchange, 40 iterations;
then Delta of the last exchange recomputed from four full energies on the final coordinates."""
import sys, time, datetime, csv
sys.path.insert(0, "tests"); sys.path.insert(0, "tests/replica")
from pathlib import Path
import numpy as np, openmm, openmm.unit as u
from conftest import load_ala2
from test_cross_exchange import cross_aux, cross_graph, T
from hdex.replica.runner import ReplicaRunner, SerialExecutor, KB
from hdex.replica.exchange import log_acceptance
log = lambda *a: print(datetime.datetime.now().strftime("%H:%M:%S"), *a, flush=True)
T0 = time.time(); log("START")
out = Path("experiments/2026-12-15_task5/smoke_ala2_cross")
ts = load_ala2(); aux = cross_aux(ts); graph = cross_graph(aux)
log("active", [str(k) for k in aux.active], "cross", [str(k) for k in aux.cross], "groups", aux._cross_info)
for s in graph.states: log("state", s.state_id, np.round(s.theta, 3))
r = ReplicaRunner(aux, graph, 500, T, "CUDA", SerialExecutor(), seed=2027, positions_nm=ts.positions, box_nm=ts.box,
                  out_dir=out, topology=ts.topology, platform_properties={"Precision": "mixed"})
t = time.time(); r.run(40); log(f"40 iterations x 4 replicas x 500 steps in {time.time()-t:.1f}s; Phi evaluations {r.n_phi_evaluations}")
seg = out / r.segments[-1]
rows = list(csv.DictReader(open(seg / "exchanges.csv")))
for e in graph.edges:
    sel = [x for x in rows if (int(x["state_i"]), int(x["state_j"])) == e]
    acc = sum(int(x["accepted"]) for x in sel)
    log(f"edge {e}: attempts {len(sel)} accepted {acc} rate {acc/max(1,len(sel)):.2f}")
phi = np.loadtxt(seg / "phi.csv", delimiter=",", skiprows=1)
log("Phi finite:", bool(np.all(np.isfinite(phi))))
# four-energy check on the final coordinates of every replica pair along the edges
beta = 1 / (KB * T)
xs = [c.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer) for c in r.contexts]
c = r.contexts[0]
def U(state, x):
    c.setPositions(x * u.nanometer); aux.set_state(c, graph.states[state])
    return c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
rep_in = {int(s): rr for rr, s in enumerate(r.state_of_replica)}
for i, j in graph.edges:
    xi, xj = xs[rep_in[i]], xs[rep_in[j]]
    direct = beta * (U(i, xj) + U(j, xi) - U(i, xi) - U(j, xj))
    cached = log_acceptance(graph.states[i].theta, graph.states[j].theta, r.phi(rep_in[i]), r.phi(rep_in[j]), beta)
    log(f"final coords edge ({i},{j}): Delta direct {direct:.6f} cached {cached:.6f} diff {cached-direct:.2e}")
import mdtraj as md
tr = md.load_dcd(str(seg / "physical.dcd"), top=md.Topology.from_openmm(ts.topology))
log(f"physical.dcd: {tr.n_frames} frames, coords finite {bool(np.all(np.isfinite(tr.xyz)))}")
log("END", f"{time.time()-T0:.1f}s")
