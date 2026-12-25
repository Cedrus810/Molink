"""新旧 kc_module 在 OpenMM Context 里(kernelcraft_region:RMSD + 路径偏置,cse auto):能量、力与每步耗时。openmm_check.py <old 模块> <new 模块>"""
import os, sys, time
sys.path.insert(0, "<repo>/experiments/2026-12-22_compose/d5")
import numpy as np, openmm as mm  # noqa: E401,E402
from common import config, context, energy_forces, system  # noqa: E402
from molink.forces.entries import kernelcraft_region as kr  # noqa: E402
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "omm"); os.makedirs(W, exist_ok=True)
pos, rng = config("cubic")[2], np.random.default_rng(2)
idx = list(range(0, 120, 3))
np.save(f"{W}/ref.npy", pos[idx] + rng.normal(scale=.02, size=(40, 3)))
np.save(f"{W}/frames.npy", np.array([pos[idx] + .01 * k + rng.normal(scale=.01, size=(40, 3)) for k in range(8)]))
G = {"indices": idx}
ops = [{"name": "r", "type": "cv_bias", "params": dict(kind="rmsd", atoms=G, ref_file="ref.npy", func="harmonic", k=500.0, at=0.0)},
       {"name": "s", "type": "cv_bias", "params": {"kind": "path_s", "atoms": G, "frames_file": "frames.npy", "lambda": 200.0, "func": "harmonic", "k": 5.0, "at": 6.0}}]
c = {}
for tag, mod in zip(("old", "new"), sys.argv[1:3]):
    s = system("cubic")
    for f in kr.build({"operators": ops, "base_dir": W, "module": mod, "cse": "auto", "plan_file": f"{W}/{tag}.txt"}, s):
        f.setForceGroup(1); s.addForce(f)
    c[tag] = context(s, "cubic")
(e0, f0), (e1, f1) = energy_forces(c["old"]), energy_forces(c["new"])
dE, dF = abs(e0 - e1) / abs(e0), np.abs(f0 - f1).max() / np.abs(f0).max()
v = {k: [] for k in c}
for r in range(6):
    for k, x in c.items():
        t0 = time.perf_counter(); x.getIntegrator().step(300); x.getState(getEnergy=True)
        if r: v[k].append((time.perf_counter() - t0) / 300 * 1e3)
print(f"E {e0:.6f} / {e1:.6f}, relative {dE:.1e}; force {dF:.1e}; ms/step old {np.median(v['old']):.4f}, new {np.median(v['new']):.4f}")
print("OPENMM", "PASS" if dE <= 1e-12 and dF <= 1e-9 else "FAIL")
