"""多 Hamiltonian 求值层在真实插件上(docs/DESIGN_2026-12-23_STATES.md)。check.py <probes|mlmm|run>
对照物:逐个状态 setParameter、整个 System 评估一次。
probes:FP64 探针模块;mlmm:水里的丙氨酸二肽(2269 原子),λ 是 MACE 的权重,λ_q 缩放一个 MM 键项(要重算);run:`molink run` 与续跑。"""
import csv, os, shutil, sys, time
R = "<repo>"
sys.path[:0] = [f"{R}/experiments/2026-12-22_reduction", f"{R}/experiments/2026-12-22_region"]
CASE = sys.argv.pop(1)
import numpy as np, openmm as mm  # noqa: E401,E402
from molink import compose  # noqa: E402
from molink.forces.states import States  # noqa: E402
HERE, fails = os.path.dirname(os.path.abspath(__file__)), 0


def check(ok, what):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)


def brute(c, state):
    old = dict(c.getParameters())
    [c.setParameter(n, v) for n, v in state.items()]
    e = c.getState(getEnergy=True).getPotentialEnergy()._value
    [c.setParameter(n, v) for n, v in old.items()]
    return e


if CASE == "probes":
    from common import DIRS, MF, X, attach, box200, config, molinkforce, probe, water
    # 力可以逐位重复的体系(共享边向量,edge_builder 定点汇总):穿插求值后轨迹应逐位相同
    s = water("cubic"); f = mm.CustomExternalForce("lam*0.1*x"); f.addGlobalParameter("lam", 0.5); f.addParticle(0); f.setForceGroup(7); s.addForce(f)
    compose.attach({"molink_compose": 1, "execution": {"edge_sharing": "vectors", "concurrency": False}, "components": [
        {"id": m, "manifest": "jax_mlp", "weight": w, "instance": {"periodic": True, "model_dirs": list(DIRS[m].values()), "force_group": 5}}
        for m, w in (("a", {"parameter": "lam", "default": 0.5}), ("b", 0.5))]}, s, log=lambda q: None)
    end = []
    for on in (False, False, True):
        c = mm.Context(s, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed", "DeterministicForces": "true"})
        c.setPositions(config("cubic")[2]); h = States(c, [{"lam": v} for v in (0.0, 0.5, 1.0)], {"lam": 0.1})
        for _ in range(40):
            c.getIntegrator().step(10); h.evaluate() if on else None
        end.append(c.getState(getPositions=True).getPositions(asNumpy=True)._value)
    check(np.array_equal(end[0], end[1]) and np.array_equal(end[0], end[2]), f"two jax models with shared edge vectors, 400 Verlet steps, 40 evaluations in between: bitwise the same (without: {np.abs(end[1] - end[0]).max():.1e}, with: {np.abs(end[2] - end[0]).max():.1e} nm)")
    LAM = {"parameter": "lam", "default": 0.25, "scale": 2.0}
    big = probe("f64", 1.0, weight={"parameter": "mu", "default": 0.0}); big["config"]["eps"] = 1e308
    own = probe("f64", 3.0, weight={"parameter": "lam", "default": 0.25}, globals={"lam": 0.25})
    for plat in ("CUDA", "Reference"):
        for name, mods, der, n_eval in (("weights", [probe("f64", 5.0), probe("fixed64", 4.0, weight=LAM), probe("f64", 7.0, observe_only=True), big], ["lam"], 2),
                                        ("weight = own parameter", [probe("f64", 5.0), own], {"lam": 0.125}, None)):
            for group in (1, 0):   # 0:与 NonbondedForce 同组
                s = box200(); attach(s, MF, {"force_group": group, "modules": mods})
                c = mm.Context(s, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName(plat), {"Precision": "mixed", "DeterministicForces": "true"} if plat == "CUDA" else {})
                c.setPositions(X)
                st = [{"lam": v} for v in np.linspace(-0.5, 1.5, 9)]
                try:
                    h = States(c, st, der if group else {"lam": 0.125})
                except ValueError as e:
                    check(False, f"{plat} {name} group {group}: {e}"); continue
                r = h.evaluate(); ref = np.array([brute(c, x) for x in st])
                d = np.abs(r["energies"] - ref).max() / np.abs(ref).max()
                slope = np.diff(ref) / 0.25; dd = np.abs(r["derivatives"]["lam"][:-1] - slope).max() / np.abs(slope).max()
                check(d <= 1e-12 and dd <= 1e-11 and (group == 0 or n_eval is None or h.evaluations == n_eval),
                      f"{plat} {name}, force group {group}: 9 states, {h.evaluations} evaluations, energies {d:.0e}, dU/dlam {dd:.0e}")
        s = box200(); attach(s, MF, {"force_group": 1, "modules": [own]}); c = mm.Context(s, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName(plat)); c.setPositions(X)
        try:
            States(c, [{"lam": 1.0}], ["lam"]); check(False, f"{plat}: no error")
        except ValueError as e:
            check("difference step" in str(e), f"{plat}: {str(e)[:120]}")
else:
    sys.argv.append("none")
    import importlib.util   # experiments/2026-12-22_region/check.py 的体系(按路径加载:别处也有 check.py)
    sp_ = importlib.util.spec_from_file_location("region_check", f"{R}/experiments/2026-12-22_region/check.py")
    region = importlib.util.module_from_spec(sp_); sys.modules["region_check"] = region; sp_.loader.exec_module(region)
    LAMS = [round(v, 2) for v in np.linspace(0, 1, 11)]

    def system():
        s = region.SYS()
        f = mm.CustomBondForce("lam_b*100*(r-0.15)^2"); f.addGlobalParameter("lam_b", 1.0)
        O = [i for i in range(s.getNumParticles()) if i not in region.PEP and s.getParticleMass(i)._value > 15]   # 区域外,离第一个水氧最近的水氧
        f.addBond(O[0], min(O[1:], key=lambda i: np.linalg.norm(region.X[i] - region.X[O[0]]))); f.setForceGroup(7); s.addForce(f)
        return s

    def spec(**kw):
        k = region.SPEC(system_patches=copy.deepcopy(region.PATCH), **kw)
        k["components"][0]["weight"] = {"parameter": "lam", "default": 1.0}
        return k
    import copy
    ST = [{"lam": v} for v in LAMS] + [{"lam": 1.0, "lam_b": 0.5}]
    if CASE == "mlmm":
        s = system(); compose.attach(spec(), s, log=lambda q: None)
        end = []
        for on in (False, False, True):   # 不穿插的跑两遍:这个模型的力不能逐位重复(diag_traj.py)
            c = mm.Context(s, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed", "DeterministicForces": "true"})
            c.setPositions(region.X); h = States(c, ST, {"lam": None, "lam_b": 0.25})
            for _ in range(10):
                c.getIntegrator().step(10)
                if on:
                    r = h.evaluate()
            end.append(c.getState(getPositions=True).getPositions(asNumpy=True)._value)
        print(h.plan_text())
        ref = np.array([brute(c, x) for x in ST]); again = np.array([brute(c, x) for x in ST])
        slope = (ref[10] - ref[0])
        check(np.abs(r["energies"] - ref).max() <= region.SUM_TOL, f"12 states vs one full evaluation each: at most {np.abs(r['energies'] - ref).max():.1e} kJ/mol (repeating the full evaluation: {np.abs(ref - again).max():.1e}; span {np.ptp(ref):.0f})")
        check(np.abs(r["derivatives"]["lam"] - slope).max() <= region.SUM_TOL, f"dU/dlam {r['derivatives']['lam'][0]:.3f} = U(1) - U(0) to {np.abs(r['derivatives']['lam'] - slope).max():.1e}")
        db = 2 * (ref[10] - ref[11])
        check(abs(r["derivatives"]["lam_b"][0] - db) <= region.SUM_TOL, f"dU/dlam_b {r['derivatives']['lam_b'][0]:.4f} vs {db:.4f}")
        d0, d1 = np.abs(end[1] - end[0]).max(), np.abs(end[2] - end[0]).max()
        check(d1 <= 10 * d0, f"100 Verlet steps with 10 evaluations of 12 states in between: positions differ by {d1:.1e} nm; two runs without any differ by {d0:.1e}")
        t = []
        for fn in (lambda: h.evaluate(), lambda: [brute(c, x) for x in ST]):
            fn(); a = time.perf_counter(); [fn() for _ in range(20)]; t.append((time.perf_counter() - a) / 20 * 1e3)
        print(f"   {h.evaluations} evaluations {t[0]:.2f} ms (with derivatives), one per state {t[1]:.2f} ms (energies only)")
    else:
        import json
        from molink.cli import main
        W = f"{HERE}/out/run_{region.A}"; shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
        import types
        mod = types.ModuleType("states_driver"); mod.driver = lambda m, i: {**region.driver(m, i), "system": system()}; sys.modules["states_driver"] = mod

        def run(out, n, lam_max=1.0):
            sp = spec(schedule={"report": 20, "save": 40}, states={"every": 10, "states": ST[:10] + [{"lam": lam_max}], "derivatives": ["lam"]})
            json.dump(sp, open(f"{W}/{out}.json", "w"))
            return main(["run", "--manifest", f"{compose.MANIFESTS}/compose.yaml", "--instance", f"{W}/{out}.json", "--driver", "states_driver:driver", "--total-steps", str(n), "--out", f"{W}/{out}"])
        read = lambda o, f="states.csv": np.array([[float(x) for x in r[:13]] for r in list(csv.reader(open(f"{W}/{o}/{f}")))[1:]])  # noqa: E731
        rc = [run("a", 80), run("b", 50), run("b", 80)]
        a, b = read("a"), read("b")
        # `molink run` 的恢复点之后重建邻居表,原子顺序不同:力的求和次序变了,比较到轨迹噪声
        check(rc == [0, 0, 0] and list(a[:, 0]) == list(range(10, 81, 10)) == list(b[:, 0]) and np.abs(a - b).max() <= 0.1, f"run 80 steps vs 50 + resume: same rows, largest difference {np.abs(a - b).max():.1e} kJ/mol")
        e = {float(r[0]): float(r[2]) for r in list(csv.reader(open(f"{W}/a/energies.csv")))[1:]}
        d = max(abs(r[11] - e[r[0]]) for r in a if r[0] in e)
        check(d <= region.SUM_TOL, f"state lam = 1 (what the run uses) = potential energy of energies.csv to {d:.1e}")
        check(run("b", 100, 0.9) == 1, "resume with other states is refused")
print(CASE, "ALL PASS" if not fails else f"{fails} FAIL"); sys.exit(bool(fails))
