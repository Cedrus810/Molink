"""TYK2–ejm_31 的 ML/MM(34078 原子;配体 32 个原子用 MACE-OFF24 medium)。check.py <static|equil|speed 模型|nve>
static:区域 = 单独 32 个原子;混合体系 = 全 MM − 配体内部 MM + ML。   equil:全 MM NVT 300 K,50 ps(2 fs),存 out/equil_<卡>.npz
speed <mm|mace_reg|mace_regcueq> [步长 fs]:每步耗时。   nve [步长 fs,缺省 1]:从 equil 出发 ML/MM 与 MM 的总能量漂移(各 10 ps;USE_CUEQ=1 用 cueq 版)"""
import json, os, sys, time
import numpy as np, openmm as mm  # noqa: E401
from molink import compose
from molink.doctor import device_arch
H = os.path.dirname(os.path.abspath(__file__)); M = f"{H}/models"; A = f"sm_{device_arch()}"
SYS = lambda k: mm.XmlSerializer.deserialize(open(f"{M}/system_{k}.xml").read())  # noqa: E731
BOX, LIG = np.load(f"{M}/box.npy"), json.load(open(f"{M}/region.json"))["atoms"]
PATCH = [{"op": "mask_region_bonded", "atoms": LIG}, {"op": "add_nonbonded_exclusions", "atoms": LIG, "on_conflict": "zero"}]
fails = 0


def check(ok, what):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)


def attach(s, model, patch=True):
    sp = {"molink_compose": 1, "execution": {"edge_sharing": "none", "concurrency": False}, "components": [{"id": "mace", "manifest": "jax_mlp", "instance": {"periodic": True, "model_dir": f"{M}/{model}_{A}", "force_group": 5}}]}
    if patch:
        sp["system_patches"] = PATCH
    return compose.attach(sp, s, log=lambda m: None)


def ctx(s, x, it=None, v=None, platform="CUDA"):
    c = mm.Context(s, it or mm.VerletIntegrator(1e-3), mm.Platform.getPlatformByName(platform), {"Precision": "mixed"} if platform == "CUDA" else {})
    c.setPositions(x)
    if v is not None:
        c.setVelocities(v)
    return c


def ef(c, **kw):
    st = c.getState(getEnergy=True, getForces=True, **kw)
    return st.getPotentialEnergy()._value, np.asarray(st.getForces(asNumpy=True)._value)


def inner_mm(x):
    """配体内部的 MM,真空,Reference 平台:静电不截断(PME 的排除修正扣掉整个 1/r),LJ 按原体系的 0.9 nm 截断和 0.8 nm 开关(配体跨度 1.32 nm)。"""
    s, t, new = SYS("mm"), mm.System(), {a: k for k, a in enumerate(LIG)}
    [t.addParticle(1.0) for _ in LIG]
    for f in s.getForces():
        for cls, num, get, add, k in ((mm.HarmonicBondForce, "getNumBonds", "getBondParameters", "addBond", 2), (mm.HarmonicAngleForce, "getNumAngles", "getAngleParameters", "addAngle", 3), (mm.PeriodicTorsionForce, "getNumTorsions", "getTorsionParameters", "addTorsion", 4)):
            if isinstance(f, cls):
                g = cls(); t.addForce(g)
                for i in range(getattr(f, num)()):
                    p = getattr(f, get)(i)
                    if set(p[:k]) <= set(new):
                        getattr(g, add)(*[new[a] for a in p[:k]], *p[k:])
        if isinstance(f, mm.NonbondedForce):
            q, lj = mm.NonbondedForce(), mm.NonbondedForce(); q.setNonbondedMethod(mm.NonbondedForce.NoCutoff); lj.setNonbondedMethod(mm.NonbondedForce.CutoffNonPeriodic)
            lj.setCutoffDistance(f.getCutoffDistance()); lj.setUseSwitchingFunction(f.getUseSwitchingFunction()); lj.setSwitchingDistance(f.getSwitchingDistance()); lj.setUseDispersionCorrection(False)
            for a in LIG:
                c, sg, ep = f.getParticleParameters(a); q.addParticle(c, sg, 0); lj.addParticle(0, sg, ep)
            for i in range(f.getNumExceptions()):
                a, b, qq, sg, ep = f.getExceptionParameters(i)
                if a in new and b in new:
                    q.addException(new[a], new[b], qq, sg, 0); lj.addException(new[a], new[b], 0, sg, ep)
            t.addForce(q); t.addForce(lj)
    return ef(ctx(t, x[LIG], platform="Reference"))


def equil():
    z = np.load(f"{H}/out/equil_{A}.npz")
    return z["x"], z["v"]


mode = sys.argv[1]
if mode == "static":
    X = np.load(f"{M}/pos_min.npy"); ref = np.load(f"{M}/mace_reg/cpu_ref_a.npz"); out = np.setdiff1d(np.arange(len(X)), LIG)
    s = SYS("ml"); attach(s, "mace_reg", False); e, F = ef(ctx(s, X), groups={5})
    al = mm.System(); [al.addParticle(12.0) for _ in LIG]; al.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in BOX]); attach(al, "mace_alone", False); e1, F1 = ef(ctx(al, X[LIG]), groups={5}); fm = np.abs(F1).max()
    TOL = 1e-3   # float32 坐标的分辨率:同一模型平移一个盒矢量,力就差 1e-4–3e-4(noise.py,out/noise_fulda.txt)
    check(np.abs(F[LIG] - F1).max() <= TOL * fm and abs(e - e1) <= 1e-8 * abs(e1) and not F[out].any() and np.abs(F - ref["F"]).max() <= TOL * fm, f"32 of {len(X)} atoms vs the model on 32 atoms: energy {abs(e - e1):.1e} kJ/mol, force {np.abs(F[LIG] - F1).max() / fm:.0e}; vs CPU {np.abs(F - ref['F']).max() / fm:.0e}; outside exactly 0")
    s = SYS("ml"); plan = attach(s, "mace_reg"); print("  ", [t for t in compose.plan_text(plan).splitlines() if "acts on" in t][0])
    eh, Fh = ef(ctx(s, X)); em, Fm = ef(ctx(SYS("mm"), X)); ei, Fi = inner_mm(X); want = Fm.copy(); want[LIG] += F1 - Fi; d = np.abs(Fh - want).max(); de = abs((eh - em) - (e1 - ei))
    check(d <= 1e-3 * np.abs(want).max() and de <= 0.1, f"hybrid = MM(all) - MM(ligand) + ML: energy {de:.1e} kJ/mol (MM inside {ei:.3f}), force {d:.1e} of max {np.abs(want).max():.0f} kJ/mol/nm")
elif mode == "equil":
    it = mm.LangevinMiddleIntegrator(300, 1.0, 0.002); it.setRandomNumberSeed(7); s = SYS("mm"); c = ctx(s, np.load(f"{M}/pos_min.npy"), it); c.setVelocitiesToTemperature(300, 7); dof = 3 * s.getNumParticles() - s.getNumConstraints() - 3
    for _ in range(5):
        it.step(5000); st = c.getState(getEnergy=True); print(f"  {st.getTime()._value:.0f} ps: E {st.getPotentialEnergy()._value:.0f} kJ/mol, T {2 * st.getKineticEnergy()._value / dof / 8.314463e-3:.0f} K", flush=True)
    st = c.getState(getPositions=True, getVelocities=True); np.savez(f"{H}/out/equil_{A}.npz", x=np.asarray(st.getPositions(asNumpy=True)._value), v=np.asarray(st.getVelocities(asNumpy=True)._value))
elif mode == "speed":
    k, dt = sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1.0; X, V = equil(); s = SYS("mm" if k == "mm" else "ml")
    if k != "mm":
        attach(s, k)
    c = ctx(s, X, mm.VerletIntegrator(dt * 1e-3), V); it = c.getIntegrator(); sync = lambda: c.getState(getEnergy=True).getPotentialEnergy()._value  # noqa: E731
    it.step(500); sync(); r = []
    for _ in range(5):
        t = time.perf_counter(); it.step(1000); e = sync(); r.append(time.perf_counter() - t)
    m = float(np.median(r)); print(f"{k} {A}: {m:.4f} ms/step ({min(r):.4f}-{max(r):.4f}); {86400 / m * dt * 1e-3:.0f} ns/day at {dt:g} fs; E {e:.0f}", flush=True)
elif mode == "nve":
    X, V = equil(); dt = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0; model = "mace_regcueq" if os.path.isdir(f"{M}/mace_regcueq_{A}") and os.environ.get("USE_CUEQ") else "mace_reg"
    for name in ("MM", "ML/MM"):
        s = SYS("mm" if name == "MM" else "ml"); [s.removeForce(i) for i in reversed(range(s.getNumForces())) if isinstance(s.getForce(i), mm.CMMotionRemover)]
        if name != "MM":
            attach(s, model)
        c = ctx(s, X, mm.VerletIntegrator(dt * 1e-3), V); it = c.getIntegrator(); it.step(int(1000 / dt)); t, E = [], []
        for _ in range(50):
            it.step(int(200 / dt)); st = c.getState(getEnergy=True); t.append(st.getTime()._value); E.append(st.getPotentialEnergy()._value + st.getKineticEnergy()._value)
        E = np.array(E); fit = np.polyfit(t, E, 1); print(f"{name}{'' if name == 'MM' else ' ' + model} {dt:g} fs: drift {fit[0]:+.2f} kJ/mol/ps over 10 ps ({fit[0] / (3 * s.getNumParticles() - s.getNumConstraints()) / 2.494 * 1e3:+.3f} mkT/ps/dof), fluctuation {np.std(E - np.polyval(fit, t)):.2f} kJ/mol", flush=True)
print(mode, "OK" if not fails else f"{fails} FAIL"); sys.exit(bool(fails))
