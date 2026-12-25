"""P12(模块自己给 dU/dλ)、P13(按批算)、observe_only 替换的 GPU 验收。check.py <replace|deriv|run|batch>。每段约一分钟以内。
对照物:逐个状态设参数、整体评估的能量及其差分。batch 要在 openmm_dev_cueq 里跑(openmm_dev 的 jax 用不了 GPU)。"""
import copy, json, os, shutil, sys, time  # noqa: E401
CASE = sys.argv.pop(1)
import numpy as np, openmm as mm  # noqa: E401,E402
from common import DIRS, MF, X, attach, box200, config, energy_forces, make, molinkforce, probe, water  # noqa: E402
from molink import compose  # noqa: E402
from molink.doctor import device_arch  # noqa: E402
from molink.forces.states import States  # noqa: E402
H, fails, A = os.path.dirname(os.path.abspath(__file__)), 0, f"sm_{device_arch()}"
SOFT = [f"{H}/models/soft_{k}_{A}" for k in "xyv"]
PROP = {"Precision": "mixed", "DeterministicForces": "true"}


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


def slope(c, state, n, h):
    """能量对参数的差分,与步长 2h 的差作误差"""
    d = lambda k: (brute(c, {**state, n: state[n] + k}) - brute(c, {**state, n: state[n] - k})) / (2 * k)  # noqa: E731
    a, b = d(h), d(2 * h)
    return (4 * a - b) / 3, abs(a - b)


def spec(sharing="none", conc=False, b_weight=None, **kw):
    """soft_pair(自己的全局参数 soft、alpha;权重 mu)+ pair_b(权重 soft)"""
    return {"molink_compose": 1, "execution": {"edge_sharing": sharing, "concurrency": conc}, "components": [
        {"id": "soft", "manifest": "jax_mlp", "weight": {"parameter": "mu", "default": 0.7}, "instance": {"periodic": True, "model_dirs": SOFT, "force_group": 5}},
        {"id": "b", "manifest": "jax_mlp", "weight": b_weight or {"parameter": "soft", "default": 1.0}, "instance": {"periodic": True, "model_dirs": list(DIRS["b"].values()), "force_group": 5}}], **kw}


ST = [{"soft": s, "alpha": a, "mu": m} for s, a, m in ((1.0, 0.2, 0.7), (0.4, 0.2, 0.7), (0.4, 0.6, 1.5), (1.3, 0.0, 0.0))]
if CASE == "replace":
    from molink.forces.replace import ReplaceError, replace_module
    for plat in ("CUDA", "Reference"):
        c, f = make({"modules": [probe("f64", 5.0), probe("f64", 8.0, observe_only=True)]}, box200, X, plat)
        f.observe(c); old = f.getModuleEnergies(c); e0 = energy_forces(c)
        try:
            replace_module(c, f, 1, config={"eps": 1e308, "rc": 1.0}); check(False, f"{plat}: an observe-only module with infinite energy was accepted")
        except ReplaceError as e:
            f.observe(c); now = f.getModuleEnergies(c)
            check("observe-only module 1" in str(e) and now == old, f"{plat}: observe-only module with infinite energy refused, the old one is back ({now[1]:.4f})")
        replace_module(c, f, 1, config={"eps": 4.0, "rc": 1.0}); f.observe(c); now = f.getModuleEnergies(c); e1 = energy_forces(c)
        check(abs(now[1] - old[1] / 2) <= 1e-12 * abs(old[1]) and e1[0] == e0[0] and np.array_equal(e1[1], e0[1]), f"{plat}: a good one is accepted ({old[1]:.4f} -> {now[1]:.4f}); the dynamics force is unchanged")
elif CASE == "deriv":
    x = config("cubic")[2]
    for sharing, conc in (("none", False), ("edges", False), ("vectors", False), ("vectors", True)):
        s = water("cubic"); sp = spec(sharing, conc, states={"every": 10, "states": ST, "derivatives": ["soft", "alpha", "mu"]})
        compose.attach(sp, s, log=lambda q: None)
        c = mm.Context(s, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName("CUDA"), PROP); c.setPositions(x)
        f = next(molinkforce.MOLINKForce.cast(q) for q in s.getForces() if molinkforce.MOLINKForce.isinstance(q))
        tag = f"{sharing}{', concurrent' if conc else ''}"
        h = States(c, ST, ["soft", "alpha", "mu"]); r = h.evaluate()
        U = np.array([brute(c, z) for z in ST]); worst = {}
        for n in ("soft", "alpha", "mu"):
            for k, z in enumerate(ST):
                w, err = slope(c, z, n, 0.02); worst[n] = max(worst.get(n, (0, 0, 0)), (abs(r["derivatives"][n][k] - w), err, abs(w)))
        rep = np.ptp([brute(c, ST[0]) for _ in range(5)])
        ok = np.abs(r["energies"] - U).max() <= 10 * rep + 1e-9 * np.abs(U).max() and all(d <= err + 1e-6 * w + 100 * rep for d, err, w in worst.values())
        check(ok, f"{tag}: energies off by {np.abs(r['energies'] - U).max():.1e} (repeat {rep:.1e}); derivative - finite difference: " + ", ".join(f"{n} {d:.1e} of {w:.0f} (step error {e:.1e})" for n, (d, e, w) in worst.items()) + f"; {h.evaluations} evaluations")
        if sharing != "none" and not conc:
            continue
        # OpenMM 自己的接口、XML、异步:系统里登记全部三个参数
        own = mm.XmlSerializer.clone(f); g = molinkforce.MOLINKForce.cast(own); g.addEnergyParameterDerivative("mu"); g.setAsyncExecution(True)   # own 持有对象
        s2 = water("cubic"); s2.addForce(own); s2 = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(s2))
        c2 = mm.Context(s2, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName("CUDA"), PROP); c2.setPositions(x); off = 0
        for k, z in enumerate(ST):
            [c2.setParameter(n, v) for n, v in z.items()]
            d = dict(c2.getState(getParameterDerivatives=True).getEnergyParameterDerivatives())
            off = max(off, *(abs(d[n] - r["derivatives"][n][k]) / max(1.0, abs(r["derivatives"][n][k])) for n in ("soft", "alpha", "mu")))
        check(off <= 1e-6, f"{tag}: Context.getState(getParameterDerivatives=True) after an XML round trip, async asked for: relative difference {off:.1e}")
        t = {}
        for name, der in (("module", ["soft", "alpha"]), ("difference", {"soft": 0.02, "alpha": 0.02})):
            hh = States(c, ST, der)
            if name == "difference":
                for p in hh.parts:
                    p.exact = set()
            hh.evaluate(); a = time.perf_counter(); [hh.evaluate() for _ in range(20)]; t[name] = (time.perf_counter() - a) / 20 * 1e3, hh.evaluations
        print(f"   {tag}: 4 states with d/dsoft, d/dalpha: " + "; ".join(f"{n} {ms:.2f} ms ({k} evaluations)" for n, (ms, k) in t.items()), flush=True)
    s = water("cubic")
    try:
        attach(s, MF, {"force_group": 1, "derivatives": ["lam"], "modules": [probe("f64", 3.0, globals={"lam": 0.25})]})
        mm.Context(s, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName("CUDA"), PROP); check(False, "no error")
    except Exception as e:  # noqa: BLE001
        check("parameter_derivatives" in str(e), f"module without parameter_derivatives is refused: {str(e)[-130:]}")
elif CASE == "run":
    from molink.cli import main
    import types
    W = f"{H}/out/run_{A}"; shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
    x, box = config("cubic")[2], np.asarray([[v._value for v in q] for q in water("cubic").getDefaultPeriodicBoxVectors()])
    mod = types.ModuleType("d_driver"); sys.modules["d_driver"] = mod
    mod.driver = lambda m, i: {"system": water("cubic"), "positions": x, "box": box, "integrator": mm.VerletIntegrator(5e-4), "platform": "CUDA", "properties": PROP, "temperature": 300.0, "seed": 7}

    def run(out, n, der):
        json.dump(spec("vectors", schedule={"report": 20, "save": 20}, states={"every": 10, "states": ST, "derivatives": der}), open(f"{W}/{out}.json", "w"))
        return main(["run", "--manifest", f"{compose.MANIFESTS}/compose.yaml", "--instance", f"{W}/{out}.json", "--driver", "d_driver:driver", "--total-steps", str(n), "--out", f"{W}/{out}"])
    one, two = {"soft": None, "alpha": None}, {"alpha": None, "soft": None}
    rc = [run("a", 60, one), run("b", 40, one), run("b", 60, two)]
    (ha, *a), (hb, *b) = [[r.split(",") for r in open(f"{W}/{o}/states.csv").read().splitlines()] for o in "ab"]
    a, b = np.array(a, float), np.array(b, float)
    check(rc == [0, 0, 0] and ha == hb and a.shape == b.shape and np.abs(a - b).max() <= 1e-6 * np.abs(a).max(), f"60 steps vs 40 + resume with the derivative keys in the other order: same header, {len(a)} rows, largest difference {np.abs(a - b).max():.1e}")
    text = open(f"{W}/b/states.csv").read(); open(f"{W}/b/states.csv", "w").write(text.replace("dU_dalpha_0", "other"))
    check(run("b", 80, one) == 1 and open(f"{W}/b/states.csv").read() == text.replace("dU_dalpha_0", "other"), "states.csv with other columns: resume refused, file untouched")
else:
    import jax
    from molink.jaxmlp.batch import BatchModel
    print("jax", jax.__version__, jax.devices(), flush=True)
    sys.argv.append("none")
    sys.path.insert(0, "<repo>/experiments/2026-12-22_region")
    import importlib.util
    sp_ = importlib.util.spec_from_file_location("region_check", "<repo>/experiments/2026-12-22_region/check.py")
    region = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(region)
    rng = np.random.default_rng(3)

    def frames(x, n, box):
        return np.array([x + rng.normal(0, 0.002, x.shape) for _ in range(n)]), np.broadcast_to(box, (n, 3, 3))

    def compare(name, system, x, box, states, der, sizes, n):
        c = mm.Context(system, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName("CUDA"), PROP); c.setPositions(x)
        P, B = frames(x, n, box); h = States(c, states, der); h.evaluate_frames(P[:2], B[:2])
        t = time.perf_counter(); ref = h.evaluate_frames(P, B); t0 = (time.perf_counter() - t) / n * 1e3
        again = h.evaluate_frames(P, B); rep = max(np.abs(again["energies"] - ref["energies"]).max(), 1e-12)
        print(f"   {name}: {n} frames x {len(states)} states one by one: {t0:.2f} ms/frame; repeat {rep:.1e} kJ/mol", flush=True)
        for size in sizes:
            q = States(c, states, der, batch=size); t = time.perf_counter(); q.evaluate_frames(P[:2], B[:2]); first = time.perf_counter() - t
            t = time.perf_counter(); r = q.evaluate_frames(P, B); dt = (time.perf_counter() - t) / n * 1e3
            dE = np.abs(r["energies"] - ref["energies"]).max(); dD = max((np.abs(r["derivatives"][k] - ref["derivatives"][k]).max() / max(1, np.abs(ref["derivatives"][k]).max()) for k in ref["derivatives"]), default=0)
            same = np.abs(ref["energies"]).max()
            check(dE <= max(region.SUM_TOL, 1e-6 * same) and dD <= 1e-5, f"{name}, batch {size}: energies off by {dE:.1e} of {same:.0f}, derivatives relative {dD:.0e}; {dt:.2f} ms/frame ({t0 / dt:.1f} x), first call {first:.0f} s")
    x, box = config("cubic")[2], np.asarray([[v._value for v in q] for q in water("cubic").getDefaultPeriodicBoxVectors()])
    s = water("cubic"); compose.attach(spec("none", states={"every": 10, "states": ST, "derivatives": ["soft", "alpha"]}), s, log=lambda q: None)
    compare("two pair models, 306 atoms", s, x, box, ST, ["soft", "alpha"], (1, 16), 48)
    s = region.SYS(); k = region.SPEC(system_patches=copy.deepcopy(region.PATCH)); k["components"][0]["weight"] = {"parameter": "lam", "default": 1.0}
    compose.attach(k, s, log=lambda q: None)
    compare("dipeptide in water, MACE on 22 atoms", s, region.X, region.BOX, [{"lam": v} for v in np.linspace(0, 1, 11)], ["lam"], (1, 16, 64), 128)
print(CASE, "ALL PASS" if not fails else f"{fails} FAIL"); sys.exit(bool(fails))
