"""TYK2–ejm_31 结合态 NVE:纯 MM、常规 ML/MM(Verlet)、隔 2 步,同一起点(坐标、盒子、速度、约束相同),内步都是 2 fs。
nve.py run <输出目录> <起点号> <ps>   每条腿存 <目录>/s<起点>_<腿>.npz,已有的跳过
nve.py show <输出目录>               每条腿:分块能量、漂移、起伏、温度、区域内最大力、配体键长偏离
起点 0 = 12-22 平衡好的坐标和速度;起点 k > 0 = 同一坐标,按种子 k 重新给速度,先用纯 MM Langevin 走 20 ps。"""
import os, sys, time  # noqa: E401
import numpy as np, openmm as mm  # noqa: E401
import mts_run as r
from molink import compose, mts
LIG = r.fe.spec()["system_patches"][0]["atoms"]; ARMS = ("mm", "mlmm", "mts2"); EVERY = 0.5   # 取样间隔 ps


def system(arm):
    s = r.driver(None, None)["system"]
    if arm != "mm":
        sp = r.spec(2); sp.pop("mts")
        if arm == "mlmm":
            sp["system_patches"] = [{"op": "mask_region_bonded", "atoms": LIG}, {"op": "add_nonbonded_exclusions", "atoms": LIG, "on_conflict": "zero"}]
        compose.attach(sp, s, log=lambda m: None)
    return s


def start(out, k):
    z = np.load(r.fe.FILES[2]); box = r.fe.start()[1]
    if k == 0:
        return z["x"], z["v"], box
    f = f"{out}/start{k}.npz"
    if not os.path.isfile(f):
        s = system("mm"); it = mm.LangevinMiddleIntegrator(r.fe.T, 1.0, 0.002); it.setRandomNumberSeed(k); c = mm.Context(s, it, mm.Platform.getPlatformByName("CUDA"), r.fe.PROP)
        c.setPeriodicBoxVectors(*box); c.setPositions(z["x"]); c.setVelocitiesToTemperature(r.fe.T, k); it.step(10000); st = c.getState(getPositions=True, getVelocities=True)
        np.savez(f, x=st.getPositions(asNumpy=True)._value, v=st.getVelocities(asNumpy=True)._value)
    z = np.load(f); return z["x"], z["v"], box


def bonds():
    """配体的键:(i, j, 平衡键长);有约束的不算。"""
    s, reg = system("mm"), set(LIG); b, = [f for f in s.getForces() if isinstance(f, mm.HarmonicBondForce)]
    held = {frozenset(s.getConstraintParameters(k)[:2]) for k in range(s.getNumConstraints())}
    q = [b.getBondParameters(k) for k in range(b.getNumBonds())]
    q = [(i, j, r0._value) for i, j, r0, _k in q if i in reg and j in reg and frozenset((i, j)) not in held]
    return np.array([[i, j] for i, j, _ in q]), np.array([x for *_, x in q])


def run(out, k, ps):
    os.makedirs(out, exist_ok=True); x, v, box = start(out, k); ij, r0 = bonds(); L = np.diag(box)
    for arm in ARMS:
        f = f"{out}/s{k}_{arm}.npz"
        if os.path.isfile(f):
            print(f, "已有,跳过"); continue
        s = system(arm); it = mts.integrator(s, [5], 2, 0.002) if arm == "mts2" else mm.VerletIntegrator(0.002); n = round(EVERY / it.getStepSize()._value)
        c = mm.Context(s, it, mm.Platform.getPlatformByName("CUDA"), r.fe.PROP); c.setPeriodicBoxVectors(*box); c.setPositions(x); c.setVelocities(v)
        rows, w, err = [], 0.0, ""
        for _ in range(round(ps / EVERY)):
            t = time.perf_counter()
            try:
                it.step(n); st = c.getState(getEnergy=True, getPositions=True, getForces=True)
            except mm.OpenMMException as e:
                err = str(e); break
            w += time.perf_counter() - t; p = st.getPositions(asNumpy=True)._value; d = p[ij[:, 0]] - p[ij[:, 1]]; d -= L * np.round(d / L)
            rows.append([st.getTime()._value, st.getPotentialEnergy()._value + st.getKineticEnergy()._value, st.getKineticEnergy()._value,
                         np.linalg.norm(st.getForces(asNumpy=True)._value[LIG], axis=1).max(), np.abs(np.linalg.norm(d, axis=1) - r0).max()])
        dof = 3 * s.getNumParticles() - s.getNumConstraints()
        np.savez(f + ".tmp.npz", rows=np.array(rows), dof=dof, wall=w, error=err); os.replace(f + ".tmp.npz", f)
        print(f"{f}: {len(rows) * EVERY:g} ps, {w:.1f} s {err}", flush=True)


def show(out):
    for f in sorted(x for x in os.listdir(out) if x.startswith("s") and x.count("_") == 1 and x.endswith(".npz")):
        z = np.load(f"{out}/{f}"); a, dof = z["rows"], int(z["dof"])
        if len(a) < 10:
            print(f"{f[:-4]:9s}: 只有 {len(a)} 个样本 {z['error']}"); continue
        t, E = a[:, 0], a[:, 1]; p = np.polyfit(t, E, 1); kT = 8.314463e-3 * 300; blocks = [b.mean() - E[0] for b in np.array_split(E, 5)]
        print(f"{f[:-4]:9s}: {t[-1]:.0f} ps, drift {p[0]:+.3f} kJ/mol/ps ({p[0] / dof / kT * 1e3:+.5f} mkT/ps/dof), rms {np.std(E - np.polyval(p, t)):.2f} kJ/mol; "
              f"5 blocks {' '.join(f'{b:+.1f}' for b in blocks)}; T {2 * a[:, 2].mean() / dof / 8.314463e-3:.1f} K; "
              f"max force {a[:, 3].max():.0f} kJ/mol/nm; max bond off {a[:, 4].max():.4f} nm {z['error']}")


if __name__ == "__main__":
    show(sys.argv[2]) if sys.argv[1] == "show" else run(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
