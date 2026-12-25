"""TYK2–ejm_31 上的多时间步(docs/DESIGN_2026-12-23_MTS.md):力对不对、每步多快、NVE 漂移。LEG=complex。内步 2 fs,X–H 约束保留。"""
import os, sys, time  # noqa: E401
import numpy as np, openmm as mm  # noqa: E401
import fe
from molink import compose, mts
z = np.load(fe.FILES[2]); X, V, BOX = z["x"], z["v"], fe.start()[1]; LIG = fe.spec()["system_patches"][0]["atoms"]; fails = 0
MASK = [{"op": "mask_region_bonded", "atoms": LIG}, {"op": "add_nonbonded_exclusions", "atoms": LIG, "on_conflict": "zero"}]
SPLIT = [{"op": "subtract_region_mm", "atoms": LIG, "force_group": 5}]


def system(patches):
    s = fe.SYS(); [s.removeForce(i) for i in reversed(range(s.getNumForces())) if isinstance(s.getForce(i), mm.CMMotionRemover)]
    if patches:
        sp = fe.spec(); sp["system_patches"] = patches; sp["components"][0].pop("weight"); compose.attach(sp, s, log=lambda m: None)
    return s


def context(s, it):
    c = mm.Context(s, it, mm.Platform.getPlatformByName("CUDA"), fe.PROP); c.setPeriodicBoxVectors(*BOX); c.setPositions(X); c.setVelocities(V)
    return c


def ef(c):
    st = c.getState(getEnergy=True, getForces=True); return st.getPotentialEnergy()._value, np.asarray(st.getForces(asNumpy=True)._value)


(e0, f0), (e1, f1) = (ef(context(system(p), mm.VerletIntegrator(1e-3))) for p in (MASK, SPLIT)); fm = np.abs(f0).max()
ok = abs(e0 - e1) <= 0.1 and np.abs(f0 - f1).max() <= 1e-3 * fm; fails += not ok   # 判据同 2026-12-22_tyk2_mlmm/check.py static
print(f"[{'PASS' if ok else 'FAIL'}] split forces = the usual ML/MM: energy off by {abs(e0 - e1):.1e} kJ/mol, force {np.abs(f0 - f1).max():.1e} of {fm:.0f}", flush=True)
PS = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
for name, patches, n in (("MM", None, 0), ("ML/MM Verlet", MASK, 0), ("ML/MM every 1", SPLIT, 1), ("ML/MM every 2", SPLIT, 2), ("ML/MM every 3", SPLIT, 3), ("ML/MM every 4", SPLIT, 4)):
    s = system(patches); k = max(n, 1); it = mts.integrator(s, [5], n, 0.002) if n else mm.VerletIntegrator(0.002); c = context(s, it); it.step(500 // k); t, E, w = [], [], []
    for _ in range(50):
        a = time.perf_counter(); m = max(1, round(PS / 50 / 0.002 / k)); it.step(m); st = c.getState(getEnergy=True); w.append((time.perf_counter() - a) / (m * k) * 1e3)
        t.append(st.getTime()._value); E.append(st.getPotentialEnergy()._value + st.getKineticEnergy()._value)
    fit = np.polyfit(t, E, 1); dof = 3 * s.getNumParticles() - s.getNumConstraints()
    print(f"{name:14s}: {np.median(w):.4f} ms per 2 fs ({86400 / np.median(w) * 2e-3:.0f} ns/day); drift {fit[0]:+.2f} kJ/mol/ps ({fit[0] / dof / 2.494 * 1e3:+.3f} mkT/ps/dof), fluctuation {np.std(E - np.polyval(fit, t)):.2f} kJ/mol", flush=True)
print("mts", "ALL PASS" if not fails else f"{fails} FAIL"); sys.exit(bool(fails))
