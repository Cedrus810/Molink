"""归约层验收(docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md §5,W2–W7)。ULP = 2^-32 kJ/mol/nm(OpenMM 力缓冲的定点单位)。"""
import copy, sys
from common import *  # noqa: F401,F403
from molink import compose
from molink.compose import graph
from molink.forces import hamiltonian, quantities
ULP, fails = 2.0 ** -32, 0
def check(ok, what):  # noqa: E302
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)
def raises(fn, needle, what):  # noqa: E302
    try:
        fn(); check(False, f"{what}: no error")
    except Exception as e:  # noqa: BLE001
        check(needle in str(e), f"{what}: {' / '.join(t.strip() for t in str(e).splitlines())[:230]}")
rel = lambda a, b: float(np.abs(np.asarray(a) - b).max() / np.abs(b).max())  # noqa: E731
def np_stats(terms):  # noqa: E302
    f = np.array(terms); m = f.mean(0)
    return np.sqrt(((f - m) ** 2).sum(-1).mean(0)), m

print("== probes (FP64 pair potentials, triclinic box)")
LAM = {"parameter": "lam", "default": 0.25, "scale": 2.0}
MODS = [probe("f32", 5.0, weight=0.5), probe("f64", 3.0, weight=-1.0), probe("fixed64", 4.0, weight=LAM), probe("f64", 7.0, observe_only=True),
        probe("f64", 1.0, weight=0.0)]
MODS[4]["config"]["eps"] = 1e308   # 能量与力溢出成 inf / nan
INST = {"modules": MODS, "statistics": [{"name": "s", "terms": [[0], [1], [2, 3]]}]}
w = np.array([0.5, -1.0, 0.5])
for plat in ("CUDA", "Reference"):
    c, f = make(INST, box200, X, plat)
    e, F = energy_forces(c)
    r, E = raw(f, c), np.array(f.getModuleEnergies(c))
    check(r[3] is None and np.isnan(E[3]) and not np.isfinite(E[4]), f"{plat}: observe-only module does not run in a normal evaluation; weight-0 module runs (E = {E[4]})")
    d = np.abs(F - sum(a * b for a, b in zip(w, r[:3]))).max()
    check(d <= 4 * ULP and abs(e - w @ E[:3]) <= 1e-12 * np.abs(E[:3]).max(), f"{plat}: F = sum w F_m to {d / ULP:.1f} ULP, E to {abs(e - w @ E[:3]):.1e}; the non-finite weight-0 module does not enter")
    raises(lambda: f.getStatisticsDeviation(c, 0), "observe(context)", f"{plat}: statistics without observe")
    o = hamiltonian.observe(c)[0]
    r = raw(f, c)
    dev, mean = np_stats([r[0], r[1], r[2] + r[3]])
    st = o["statistics"]["s"]
    check(rel(st["deviation"], dev) <= 1e-14 and rel(st["mean_forces"], mean) <= 1e-14 and st["max_atom"] == int(dev.argmax()), f"{plat}: deviation / mean force vs numpy {rel(st['deviation'], dev):.1e} / {rel(st['mean_forces'], mean):.1e}; max {st['max']:.3f} at atom {st['max_atom']}")
    check(np.isfinite(o["energies"][3]) and np.array_equal(energy_forces(c)[1], F), f"{plat}: observe runs module 3; forces of the next evaluation unchanged")
    W = np.array([[1, 0, 0, 0, 0], [0.5, -1, 0.5, 0, 0], [0, 0, 0, 1, 0]], float)
    U = hamiltonian.energy_matrix(o["energies"], W)
    check(np.allclose(U, [o["energies"][0], e, o["energies"][3]], rtol=1e-13, atol=0), f"{plat}: energy matrix, row 1 = energy of the driving Hamiltonian")
    e1 = []
    for lam in (0.75, -0.25):
        c.setParameter("lam", lam); e1.append(energy_forces(c)[0])
        r = raw(f, c); d = np.abs(energy_forces(c)[1] - (0.5 * r[0] - r[1] + 2 * lam * r[2])).max()
        check(d <= 4 * ULP, f"{plat}: lam = {lam} takes effect at the next evaluation, {d / ULP:.1f} ULP")
    dl = hamiltonian.parameter_derivative(f, f.getModuleEnergies(c), "lam")
    check(abs(dl - (e1[0] - e1[1])) <= 1e-12 * abs(dl), f"{plat}: dE/dlam {dl:.6f} = difference {e1[0] - e1[1]:.6f}")
    if plat == "CUDA":
        F0 = F
    else:
        check(rel(F, F0) <= 1e-5, f"Reference vs CUDA (float32 module inputs folded differently): {rel(F, F0):.1e}")
    del c, f
for kw in ({"concurrent_modules": True}, {"async_execution": True}, {"concurrent_modules": True, "async_execution": True}):
    c, f = make({**INST, **kw}, box200, X)
    a = energy_forces(c); o = hamiltonian.observe(c)[0]["statistics"]["s"]
    c.setParameter("lam", 0.5); b = energy_forces(c)[1]
    c2, _ = make(INST, box200, X); c2.setParameter("lam", 0.5)
    check(np.array_equal(a[1], F0) and rel(o["deviation"], dev) <= 1e-6 and np.array_equal(b, energy_forces(c2)[1]), f"{'+'.join(kw)}: forces bitwise the same as the single stream, before and after changing lam")
    del c, c2, f

print("== trajectories with observe() in between (Verlet, 400 steps)")
for name, inst, base, x in (("probes", INST, box200, X), ("jax vectors", None, lambda: water("cubic"), config("cubic")[2])):
    inst = inst or graph.build(models(water("cubic"), (0.5, 0.5)), "vectors", False, LIBS, statistics="models")
    end = []
    for mode in ("plain", "observe", "getState"):
        for g in (1, 0):
            c, f = make(inst, base, x, group=g)
            for _ in range(40):
                c.getIntegrator().step(10)
                f.observe(c) if mode == "observe" else c.getState(getForces=True, groups={g}) if mode == "getState" else None
            end.append(np.asarray(c.getState(getPositions=True).getPositions(asNumpy=True)._value))
    p1, p0, o1, o0, s1, s0 = end
    d = max(np.abs(o1 - p1).max(), np.abs(o0 - p0).max())
    check(np.array_equal(o1, s1) and np.array_equal(o0, s0), f"{name}: observe = getState(groups) bitwise; largest difference to no call at all {d:.1e} nm")

print("== pair_mlp, two models")
ref = {}
for n, m in enumerate("ab"):
    c, _ = make({"modules": graph.build(models(water("cubic"))[n:n + 1], "none", False, LIBS)["modules"]}, lambda: water("cubic"), config("cubic")[2])
    ref[m] = energy_forces(c)
tol = 2e-6   # 三种共享方式之间的 float32 差(experiments/2026-12-16_shared_edges)
L2 = {"parameter": "mix", "default": 0.3}
W2 = (0.7, L2)
sd, sm = np_stats([ref["a"][1], ref["b"][1]])
for sh in graph.SHARING:
    for conc in (False, True):
        g = graph.build(models(water("cubic"), W2), sh, conc, LIBS, {"report_virial": True, "report_atom_energies": True}, "models")
        c, f = make(g, lambda: water("cubic"), config("cubic")[2])
        e, F = energy_forces(c)
        ex, FX = 0.7 * ref["a"][0] + 0.3 * ref["b"][0], 0.7 * ref["a"][1] + 0.3 * ref["b"][1]
        o = hamiltonian.observe(c)[0]; st = o["statistics"]["models"]
        ok = rel(F, FX) <= tol and abs(e - ex) <= 1e-9 * abs(ex) and rel(st["deviation"], sd) <= tol and rel(st["mean_forces"], sm) <= tol
        check(ok, f"{sh}{' concurrent' if conc else ''}: weighted force {rel(F, FX):.0e}, energy {abs(e - ex) / abs(ex):.0e}, deviation {rel(st['deviation'], sd):.0e} (max {st['max']:.2f} at {st['max_atom']}), mean force {rel(st['mean_forces'], sm):.0e}")
        c.setParameter("mix", -0.5)
        e, F = energy_forces(c); FX = 0.7 * ref["a"][1] - 0.5 * ref["b"][1]
        ea, vir = quantities.atom_energies(c), quantities.virial(c)
        parts = [np.array(f.getModuleVirial(c, m)) for m in range(f.getNumModules()) if f.getModuleProducesForces(m) and not f.getModuleObserveOnly(m)]
        check(rel(F, FX) <= tol and abs(ea.sum() - e) <= 1e-9 * abs(e) and rel(vir.ravel(), 0.7 * parts[0] - 0.5 * parts[1]) <= 1e-14, f"  mix = -0.5: force {rel(F, FX):.0e}; weighted atom energies sum to E, weighted virial")
g = graph.build(models(water("cubic"), (None, None), (False, True)), "vectors", False, LIBS)
c, f = make(g, lambda: water("cubic"), config("cubic")[2])
e, F = energy_forces(c)
f.observe(c); r = raw(f, c); E = f.getModuleEnergies(c)
check(rel(F, ref["a"][1]) <= tol and abs(E[2] - ref["b"][0]) <= 1e-9 * abs(ref["b"][0]) and rel(r[-1], ref["b"][1]) <= tol, f"model a drives, model b only observed: force {rel(F, ref['a'][1]):.0e}, E_b {E[2]:.4f}")

print("== refused configurations")
g = graph.build(models(water("cubic"), W2), "vectors", False, LIBS)
bad = copy.deepcopy(g); bad["modules"][-1]["config"]["grad_weights"] = [1.0, 1.0]
W = lambda i: make(i, lambda: water("cubic"), config("cubic")[2])  # noqa: E731
raises(lambda: W(bad), "reduces it with weight", "backward reduction with other weights than the models")
check(any("reduces it with weight" in p for p in graph.contract_problems(bad, 306, True)) and not graph.contract_problems(g, 306, True), "same found by HamiltonianIR without a Context")
bad = copy.deepcopy(g); bad["modules"][0]["observe_only"] = True
raises(lambda: W(bad), "which is observe-only", "driving modules reading an observe-only producer")
bad = copy.deepcopy(g); bad["modules"][-1]["weight"] = 2.0
raises(lambda: W(bad), "module weight of its own", "weight on the reducing module")
raises(lambda: make({"modules": MODS[:2], "statistics": [{"name": "s", "terms": [[0]]}]}, box200, X), "at least 2 terms", "statistics with one term")
raises(lambda: make({"modules": [probe("f64", 1.0, weight=2.0, observe_only=True)]}, box200, X), "observe-only", "weight on an observe-only module")

print("== XML and molink.compose")
s = box200(); attach(s, MF, {"force_group": 1, **INST})
t = mm.XmlSerializer.serialize(s); s2 = mm.XmlSerializer.deserialize(t)
c = mm.Context(s2, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"}); c.setPositions(X)
F = energy_forces(c)[1]; o = hamiltonian.observe(c)[0]["statistics"]["s"]
check(mm.XmlSerializer.serialize(s2) == t and np.array_equal(F, F0) and rel(o["deviation"], dev) <= 1e-6, "XML round trip: same text, same forces, statistics kept")
sp = {"molink_compose": 1, "execution": {"edge_sharing": "vectors", "concurrency": False, "statistics": True},
      "components": [{"id": m, "manifest": "jax_mlp", "weight": 0.5, "instance": {"periodic": True, "model_dirs": list(DIRS[m].values()), "force_group": 1}} for m in "ab"]}
s = water("cubic"); plan = compose.attach(sp, s, log=lambda m: None)
c = mm.Context(s, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"}); c.setPositions(config("cubic")[2])
F = energy_forces(c)[1]; o = hamiltonian.observe(c)[0]["statistics"]["models"]
check(rel(F, sm) <= tol and rel(o["deviation"], sd) <= tol and plan["model_groups"][0]["statistics"]["terms"] == ["a", "b"], f"compose, two models of weight 0.5: driving force = mean force {rel(F, sm):.0e}")
print("ALL PASS" if not fails else f"{fails} FAIL"); sys.exit(bool(fails))
