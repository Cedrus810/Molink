"""M6 physical-state check (NOT RUN; needs the user's "跑" and a plan table): ala2 HREX with frozen states vs plain MD,
phi/psi distributions compared with ks_two_sample_effective (ESS-corrected). Usage:
  PYTHONPATH=src $PY experiments/2026-12-16_m4/physical_state_check.py <out_dir> <n_iterations> <steps_per_exchange>
      [plain|cross|md] [existing_md.dcd]
Seeds from env HREX_SEED (default 11) and MD_SEED (default 12). md: plain MD only (n_iterations * 4 frames).
plain (default): states of tests/replica/test_runner.py (no Cross-PME block).
cross: states of tests/replica/test_cross_exchange.py (independent Cross-PME block, CUDA module).
existing_md.dcd: reuse a plain-MD trajectory of the same system / T / frame interval instead of running MD.
Writes: <out_dir>/hrex/segment_*/physical.dcd, <out_dir>/md/traj.dcd (unless reused), <out_dir>/compare.json.
"""
import json, os, sys, time
sys.path.insert(0, "tests"); sys.path.insert(0, "tests/replica")
from pathlib import Path
import numpy as np, openmm, openmm.unit as u
from openmm.app import DCDFile
from conftest import load_ala2
from test_runner import ala2_aux, ala2_graph, T
from test_cross_exchange import cross_aux, cross_graph
from hdex.replica.runner import ReplicaRunner, SerialExecutor
from hdex.analysis.ess import ess, ks_two_sample_effective

out, n_it, spe = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
mode = sys.argv[4] if len(sys.argv) > 4 else "plain"
md_reuse = Path(sys.argv[5]) if len(sys.argv) > 5 else None
ts = load_ala2()
if mode == "cross":
    aux = cross_aux(ts); graph = cross_graph(aux)
else:
    aux = ala2_aux(ts); graph = ala2_graph(aux)
HREX_SEED, MD_SEED = int(os.environ.get("HREX_SEED", 11)), int(os.environ.get("MD_SEED", 12))
print(time.strftime("%H:%M:%S"), "mode", mode, "cross blocks", [str(k) for k in aux.cross], "seeds", HREX_SEED, MD_SEED,
      flush=True)
t0 = time.time()
r = None
if mode != "md":
    r = ReplicaRunner(aux, graph, spe, T, "CUDA", SerialExecutor(), seed=HREX_SEED, positions_nm=ts.positions,
                      box_nm=ts.box, out_dir=out / "hrex", topology=ts.topology, platform_properties={"Precision": "mixed"})
    r.run(n_it)
t_hrex = time.time() - t0
# plain MD with the same total number of steps as all HREX replicas together (equal GPU budget)
md_path = md_reuse if md_reuse is not None else out / "md" / "traj.dcd"
t_md = None
if md_reuse is None:
  integ = openmm.LangevinMiddleIntegrator(T * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
  integ.setRandomNumberSeed(MD_SEED)
  c = openmm.Context(ts.system, integ, openmm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
  c.setPeriodicBoxVectors(*ts.box); c.setPositions(ts.positions * u.nanometer); c.setVelocitiesToTemperature(T * u.kelvin, MD_SEED)
  (out / "md").mkdir(parents=True, exist_ok=True)
  t0 = time.time()
  with open(out / "md" / "traj.dcd", "wb") as f:
      dcd = DCDFile(f, ts.topology, 0.002 * spe)
      for _ in range(n_it * graph.n_states):
          integ.step(spe)
          st = c.getState(getPositions=True)
          dcd.writeModel(st.getPositions(), periodicBoxVectors=st.getPeriodicBoxVectors())
  t_md = time.time() - t0
print(time.strftime("%H:%M:%S"), f"hrex {t_hrex:.0f}s md {t_md}", flush=True)
if mode == "md":
    (out / "compare.json").write_text(json.dumps({"mode": "md", "md_seed": MD_SEED, "t_md_s": t_md}, indent=1))
    sys.exit(0)
import mdtraj as md
top = md.Topology.from_openmm(ts.topology)
hx = md.join([md.load_dcd(str(out / "hrex" / s / "physical.dcd"), top=top) for s in r.segments])
mx = md.load_dcd(str(md_path), top=top)
idx = [[4, 6, 8, 14], [6, 8, 14, 16]]  # phi, psi (ala2 amber atom order)
res = {"mode": mode, "hrex_seed": HREX_SEED, "md_seed": MD_SEED, "md_traj": str(md_path), "t_hrex_s": t_hrex, "t_md_s": t_md, "n_hrex": hx.n_frames, "n_md": mx.n_frames}
for name, col in (("phi", 0), ("psi", 1)):
    a = md.compute_dihedrals(hx, [idx[col]])[:, 0]
    b = md.compute_dihedrals(mx, [idx[col]])[:, 0]
    ea, eb = ess(np.cos(a)), ess(np.cos(b))
    d, p = ks_two_sample_effective(a, b, ea, eb)
    res[name] = {"ess_hrex": ea, "ess_md": eb, "ks_d": d, "ks_p": p}
(out / "compare.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
