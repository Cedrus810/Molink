"""Task 5 smoke: ala2 HREX on CUDA (181), K = 4 states from tests/replica/test_runner.py (theta values chosen by
Claude, smoke only), 500 steps (1 ps) per exchange, 40 iterations. Reports per-edge acceptance, NaN check, DCD frames."""
import sys, time, datetime, csv
sys.path.insert(0, "tests"); sys.path.insert(0, "tests/replica")
from pathlib import Path
import numpy as np
from conftest import load_ala2
from test_runner import ala2_aux, ala2_graph, T
from hdex.replica.runner import ReplicaRunner, SerialExecutor
log = lambda *a: print(datetime.datetime.now().strftime("%H:%M:%S"), *a, flush=True)
T0 = time.time(); log("START")
out = Path("experiments/2026-12-15_task5/smoke_ala2")
ts = load_ala2(); aux = ala2_aux(ts); graph = ala2_graph(aux)
for s in graph.states: log("state", s.state_id, dict(zip(map(str, aux.active), np.round(s.theta, 4))))
r = ReplicaRunner(aux, graph, 500, T, "CUDA", SerialExecutor(), seed=2026, positions_nm=ts.positions, box_nm=ts.box,
                  out_dir=out, topology=ts.topology, platform_properties={"Precision": "mixed"})
t = time.time(); r.run(40); log(f"40 iterations x 4 replicas x 500 steps in {time.time()-t:.1f}s; Phi evaluations {r.n_phi_evaluations}")
r.checkpoint(out / "chk")
rows = list(csv.DictReader(open(out / "segment_00000000" / "exchanges.csv")))
for e in graph.edges:
    sel = [x for x in rows if (int(x["state_i"]), int(x["state_j"])) == e]
    acc = sum(int(x["accepted"]) for x in sel)
    log(f"edge {e}: attempts {len(sel)} accepted {acc} rate {acc/max(1,len(sel)):.2f}  mean Delta {np.mean([float(x['delta']) for x in sel]):.3f}")
phi = np.loadtxt(out / "segment_00000000" / "phi.csv", delimiter=",", skiprows=1)
log("Phi finite:", bool(np.all(np.isfinite(phi))), " final permutation", list(r.state_of_replica))
import mdtraj as md
tr = md.load_dcd(str(out / "segment_00000000" / "physical.dcd"), top=md.Topology.from_openmm(ts.topology))
log(f"physical.dcd: {tr.n_frames} frames, {tr.n_atoms} atoms, coords finite {bool(np.all(np.isfinite(tr.xyz)))}")
phi_psi = md.compute_dihedrals(tr, [[4, 6, 8, 14], [6, 8, 14, 16]])
log("ala2 phi/psi (deg) first/last frame:", np.degrees(phi_psi[0]).round(1), np.degrees(phi_psi[-1]).round(1))
log("END", f"{time.time()-T0:.1f}s")
