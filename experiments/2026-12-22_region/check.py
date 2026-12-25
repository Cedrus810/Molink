"""区域模型(GPU):水里的丙氨酸二肽,22 个原子用 MACE-OFF,其余 Amber。check.py [static|nve|run]
static:区域 = 单独 22 个原子;混合体系 = 全 MM − 区域内部 MM + ML(内部 MM 用另建的 22 原子真空 System 在 Reference 平台上算)。
nve:4000 步 × 0.5 fs 的总能量漂移,对照同一体系全 MM。run:`molink run` 走一遍(补丁 + 区域模型)。"""
import copy, json, os, sys
import numpy as np, openmm as mm  # noqa: E401
from openmm import unit as u
from molink import compose
from molink.doctor import device_arch
from molink.forces import quantities
H = os.path.dirname(os.path.abspath(__file__)); M = f"{H}/models"; A = f"sm_{device_arch()}"
SYS = lambda: mm.XmlSerializer.deserialize(open(f"{M}/system.xml").read())  # noqa: E731
X, BOX, PEP = np.load(f"{M}/pos.npy"), np.load(f"{M}/box.npy"), json.load(open(f"{M}/region.json"))["atoms"]
PATCH = [{"op": "mask_region_bonded", "atoms": PEP}, {"op": "add_nonbonded_exclusions", "atoms": PEP, "on_conflict": "zero"}]
SPEC = lambda **kw: {"molink_compose": 1, "execution": {"edge_sharing": "none", "concurrency": False}, "components": [  # noqa: E731
    {"id": "mace", "manifest": "jax_mlp", "instance": {"periodic": True, "model_dir": f"{M}/mace_reg_{A}", "force_group": 5}}], **kw}
fails = 0
SUM_TOL = 1e-2   # kJ/mol:相互作用能 -95 eV 是 float32(刻度 2^-17 eV = 7.4e-4 kJ/mol),取它的 1e-6(约 12 个刻度);原来的 1.3e-3 不到 2 个刻度


def check(ok, what):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)


def ctx(s, x, dt=5e-4, platform="CUDA"):
    c = mm.Context(s, mm.VerletIntegrator(dt), mm.Platform.getPlatformByName(platform), {"Precision": "mixed"} if platform == "CUDA" else {})
    c.setPositions(x)
    return c


def ef(c, **kw):
    st = c.getState(getEnergy=True, getForces=True, **kw)
    return st.getPotentialEnergy()._value, np.asarray(st.getForces(asNumpy=True)._value)


def inner_mm():
    """区域内部的 MM 项,真空、无截断(区域最大跨度 0.892 nm < 0.9 nm 截断,所以 LJ 也没被截)"""
    s, t, new = SYS(), mm.System(), {a: k for k, a in enumerate(PEP)}
    for a in PEP:
        t.addParticle(s.getParticleMass(a))
    for f in s.getForces():
        if isinstance(f, mm.HarmonicBondForce):
            g = mm.HarmonicBondForce(); [g.addBond(new[p[0]], new[p[1]], *p[2:]) for p in map(f.getBondParameters, range(f.getNumBonds())) if p[0] in new and p[1] in new]
        elif isinstance(f, mm.HarmonicAngleForce):
            g = mm.HarmonicAngleForce(); [g.addAngle(*[new[i] for i in p[:3]], *p[3:]) for p in map(f.getAngleParameters, range(f.getNumAngles())) if set(p[:3]) <= set(new)]
        elif isinstance(f, mm.PeriodicTorsionForce):
            g = mm.PeriodicTorsionForce(); [g.addTorsion(*[new[i] for i in p[:4]], *p[4:]) for p in map(f.getTorsionParameters, range(f.getNumTorsions())) if set(p[:4]) <= set(new)]
        elif isinstance(f, mm.NonbondedForce):
            g = mm.NonbondedForce(); g.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
            [g.addParticle(*f.getParticleParameters(a)) for a in PEP]
            [g.addException(new[p[0]], new[p[1]], *p[2:]) for p in map(f.getExceptionParameters, range(f.getNumExceptions())) if p[0] in new and p[1] in new]
        else:
            raise SystemExit(f"unexpected force {type(f).__name__}")
        t.addForce(g)
    return ef(ctx(t, X[PEP], platform="Reference"))


def driver(m, i):
    return {"system": SYS(), "positions": X, "box": BOX, "integrator": mm.VerletIntegrator(5e-4), "platform": "CUDA", "properties": {"Precision": "mixed", "DeterministicForces": "true"}, "temperature": 300.0, "seed": 7}


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "static"
    if mode == "static":
        s = SYS(); compose.attach(SPEC(execution={"edge_sharing": "none", "concurrency": False, "report_virial": True, "report_atom_energies": True}), s, log=lambda m: None)
        c = ctx(s, X); e, F = ef(c, groups={5}); w, ea = quantities.virial(c), quantities.atom_energies(c)
        al = mm.System(); [al.addParticle(12.0) for _ in PEP]; al.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in BOX])
        sp = SPEC(); sp["components"][0]["instance"]["model_dir"] = f"{M}/mace_alone_{A}"; compose.attach(sp, al, log=lambda m: None)
        e1, F1 = ef(ctx(al, X[PEP]), groups={5})
        ref = np.load(f"{M}/mace_reg/cpu_ref_a.npz"); out = np.setdiff1d(np.arange(len(X)), PEP); fm = np.abs(F1).max()
        check(np.abs(F[PEP] - F1).max() <= 1e-4 * fm and abs(e - e1) <= 1e-8 * abs(e1) and not F[out].any(), f"region of 22 in {len(X)} atoms vs the same model on 22 atoms: energy {abs(e - e1):.1e} kJ/mol, force {np.abs(F[PEP] - F1).max() / fm:.0e}; forces outside are exactly 0")
        check(np.abs(F - ref["F"]).max() <= 1e-4 * fm and np.abs(w.ravel() - ref["virial"].ravel()).max() <= 1e-4 * np.abs(w).max() and abs(ea.sum() - e) <= SUM_TOL and not ea[out].any(), f"vs the CPU reference: force {np.abs(F - ref['F']).max() / fm:.0e}, virial {np.abs(w.ravel() - ref['virial'].ravel()).max() / np.abs(w).max():.0e}; atom energies sum to E within {abs(ea.sum() - e):.1e} kJ/mol, 0 outside")
        s = SYS(); plan = compose.attach(SPEC(), s, log=lambda m: None); print("  without patches:", [t for t in compose.plan_text(plan).splitlines() if "acts on" in t][0])
        s = SYS(); plan = compose.attach(SPEC(system_patches=PATCH), s, log=lambda m: None); print("  with patches:   ", [t for t in compose.plan_text(plan).splitlines() if "acts on" in t][0])
        check(plan["components"][0]["region"]["mm_terms_inside"] == {"bonded": {}, "nonbonded_pairs": 0, "constraints": 0}, "report: no MM term left inside after the patches")
        eh, Fh = ef(ctx(s, X)); em, Fm = ef(ctx(SYS(), X)); ei, Fi = inner_mm()
        want = Fm.copy(); want[PEP] += F1 - Fi
        d, de = np.abs(Fh - want).max(), abs((eh - em) - (e1 - ei))
        check(d <= 1e-4 * np.abs(want).max() and de <= 1e-2, f"hybrid = MM(all) - MM(inside) + ML: energy {de:.1e} kJ/mol (MM inside {ei:.3f}), force {d:.1e} of max {np.abs(want).max():.0f} kJ/mol/nm")
    elif mode == "nve":
        for name, patched in (("MM", False), ("ML/MM", True)):
            s = SYS()
            if patched:
                compose.attach(SPEC(system_patches=PATCH), s, log=lambda m: None)
            c = ctx(s, X); c.setVelocitiesToTemperature(300, 7); it = c.getIntegrator(); it.step(400); t, E = [], []
            import time; a = time.time()
            for k in range(40):
                it.step(100); st = c.getState(getEnergy=True); t.append(st.getTime()._value); E.append(st.getPotentialEnergy()._value + st.getKineticEnergy()._value)
            E = np.array(E); slope = np.polyfit(t, E, 1)[0]; dof = 3 * len(X) - s.getNumConstraints()
            print(f"{name}: {(time.time() - a) / 4000 * 1e3:.2f} ms/step; total energy drift {slope:+.2f} kJ/mol/ps ({slope / dof / 2.494 * 1e3:+.2f} mkT/ps/dof), fluctuation {np.std(E - np.polyval(np.polyfit(t, E, 1), t)):.2f} kJ/mol", flush=True)
    else:
        from molink.cli import main
        import shutil
        W = f"{H}/out/run_{A}"; shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
        json.dump(SPEC(system_patches=PATCH, schedule={"report": 20, "save": 40}), open(f"{W}/spec.json", "w"))
        argv = ["run", "--manifest", f"{compose.MANIFESTS}/compose.yaml", "--instance", f"{W}/spec.json", "--driver", "check:driver"]
        rc = [main(argv + ["--total-steps", str(n), "--out", f"{W}/{o}"]) for o, n in (("a", 120), ("b", 40), ("b", 120))]
        r = [np.loadtxt(f"{W}/{o}/energies.csv", delimiter=",", skiprows=1, usecols=range(5)) for o in "ab"]
        check(rc == [0, 0, 0] and np.abs(r[0] - r[1]).max() <= 1e-7 * np.abs(r[0]).max(), f"molink run with patches and a region model; interrupted = continuous to {np.abs(r[0] - r[1]).max():.1e} kJ/mol of {np.abs(r[0]).max():.0f}")
    print(mode, "ALL PASS" if not fails else f"{fails} FAIL"); sys.exit(bool(fails))
