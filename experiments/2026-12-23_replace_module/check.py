"""运行中替换模块(docs/DESIGN_2026-12-23_REPLACE_MODULE.md)。check.py <probes|jax>。对照物:从头用新模块建的 Context。"""
import copy, json, sys, time
CASE = sys.argv.pop(1)
sys.path.insert(0, "<repo>/experiments/2026-12-22_reduction")
from common import *  # noqa: F401,F403
from molink import compose
from molink.compose import graph
from molink.forces.replace import ReplaceError, replace_module
fails = 0


def check(ok, what):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)


def refused(fn, needle, what, same):
    """换不成:报错说明原因;旧模块的力逐位不变,能量的变化不大于什么都不换时连算 5 次的跳动(JAX 能量最后一位会跳)"""
    rep = [same() for _ in range(5)]; before = rep[0]; jump = max(q[0] for q in rep) - min(q[0] for q in rep)
    try:
        fn(); check(False, f"{what}: no error")
    except ReplaceError as e:
        after = same()
        dE, dF = abs(after[0] - before[0]), float(np.abs(after[1] - before[1]).max())
        check(needle in str(e) and dF == 0 and dE <= max(2 * jump, 4 * np.spacing(abs(before[0]))), f"{what}: refused; old forces off by {dF:.0e}, energy {dE:.0e} (5 repeats without any replacement: {jump:.0e}) | {' / '.join(str(e).split(chr(10)))[:200]}")


def free_mb():
    import subprocess
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])


if CASE == "probes":
    P5, P8, P3 = probe("f64", 5.0), probe("f64", 8.0), probe("f64", 3.0, weight={"parameter": "lam", "default": 0.5})
    lib = lambda k: f"{P}/libmolink_abi_v1_probe_{k}.so"  # noqa: E731
    for plat, kw in (("CUDA", {}), ("CUDA", {"concurrent_modules": True, "async_execution": True}), ("Reference", {})):
        tag = f"{plat}{' concurrent + async' if kw else ''}"
        i = lambda m: {"modules": copy.deepcopy([m, P3]), **kw}  # noqa: E731

        c, f = make(i(P5), box200, X, plat); want, _ = make(i(P8), box200, X, plat); other, of = make(i(P5), box200, X, plat)
        e5, ref = energy_forces(c), energy_forces(want)
        r = replace_module(c, f, 0, config=P8["config"]); got = energy_forces(c)
        check(got[0] == ref[0] and np.array_equal(got[1], ref[1]) and got[0] != e5[0] and r["old_status"] == "", f"{tag}: after the replacement = a Context built with the new module, bitwise (E {e5[0]:.3f} -> {got[0]:.3f})")
        s2 = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(c.getSystem())); c2 = mm.Context(s2, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName(plat), {"Precision": "mixed", "DeterministicForces": "true"} if plat == "CUDA" else {}); c2.setPositions(X)
        check(energy_forces(c2)[0] == ref[0] and energy_forces(other)[0] == e5[0], f"{tag}: System XML has the new module; another Context keeps the old one")
        c.setParameter("lam", 2.0); want.setParameter("lam", 2.0)
        check(energy_forces(c)[0] == energy_forces(want)[0], f"{tag}: weight parameters still act")
        same = lambda: energy_forces(c)  # noqa: E731
        refused(lambda: replace_module(c, f, 0, library="/nope/libx.so"), "cannot load module", f"{tag}, missing library", same)
        refused(lambda: replace_module(c, f, 0, config={"eps": 1.0}), "needs eps and rc", f"{tag}, create fails", same)
        refused(lambda: replace_module(c, f, 0, library=lib("f32")), "another force buffer type", f"{tag}, other force format", same)
        refused(lambda: replace_module(c, f, 0, config={"eps": 1e308, "rc": 1.0}), "old one is back", f"{tag}, infinite energy", same)
        back = replace_module(c, f, 0, config=P5["config"]); c.setParameter("lam", 0.5); a = energy_forces(c)
        check(a[0] == e5[0] and np.array_equal(a[1], e5[1]), f"{tag}: back to the first module: bitwise the first result")
        replace_module(c, f, 0, config={**P5["config"], "fail_at": 2})
        [energy_forces(c) for _ in range(3)]
        r = replace_module(c, f, 0, config=P5["config"])
        check("injected failure" in r["old_status"] and f.checkModuleStatuses(c) == 2, f"{tag}: a failed module is replaced and its error reported: {r['old_status'].strip()[:120]}")
        if plat == "CUDA":
            t, tf = make(i(probe("f32", 5.0)), box200, X, plat)
            refused(lambda: replace_module(t, tf, 0, library=lib("ortho")), "triclinic", f"{tag}, module without triclinic support", lambda: energy_forces(t))
            del t, tf
        del c, c2, want, other, f, of
elif CASE == "mace":   # 重模型:二肽 ML/MM(2269 原子),MACE naive 版换成它自己
    import importlib.util
    sp = importlib.util.spec_from_file_location("region_check", f"{R}/experiments/2026-12-22_region/check.py"); region = importlib.util.module_from_spec(sp); sp.loader.exec_module(region)
    s = region.SYS(); compose.attach(region.SPEC(system_patches=copy.deepcopy(region.PATCH)), s, log=lambda q: None)
    c = region.ctx(s, region.X); f = next(molinkforce.MOLINKForce.cast(q) for q in s.getForces() if molinkforce.MOLINKForce.isinstance(q))
    rep = [energy_forces(c) for _ in range(5)]; noise = max(np.abs(q[1] - rep[0][1]).max() for q in rep); m0, dt = free_mb(), []
    for _ in range(5):
        t = time.perf_counter(); replace_module(c, f, 0, model_dir=f"{region.M}/mace_reg_{region.A}"); dt.append(time.perf_counter() - t)
    got = energy_forces(c); d = np.abs(got[1] - rep[0][1]).max()
    check(d <= 1e-5 * np.abs(got[1]).max() and abs(got[0] - rep[0][0]) <= region.SUM_TOL, f"MACE replaced by itself 5 times: force off by {d:.1e} (5 repeats without: {noise:.1e}; largest {np.abs(got[1]).max():.0f}), energy {abs(got[0] - rep[0][0]):.1e}; {np.median(dt) * 1e3:.0f} ms each; GPU memory {m0} -> {free_mb()} MB")
else:
    for sharing in ("vectors", "edges", "none"):
        for conc in ((False, True) if sharing == "vectors" else (False,)):
            tag = f"pair_mlp, {sharing}{', concurrent' if conc else ''}"
            form = {"vectors": "v", "edges": "y", "none": "x"}[sharing]
            forms = {json.load(open(f"{d}/meta.json"))["form"]: k for k, d in DIRS["a"].items()}
            form = forms[{"vectors": "shared_vec", "edges": "shared_edges", "none": "edges"}[sharing]]
            base, x = (lambda: water("cubic")), config("cubic")[2]
            inst = lambda swap: graph.build([{**m, "variants": n["variants"]} for m, n in zip(models(water("cubic")), (models(water("cubic"))[::-1] if swap else models(water("cubic"))))], sharing, conc, LIBS)  # noqa: E731
            n_model = 0 if sharing == "none" else 1
            c, f = make(inst(False), base, x)
            one = graph.build([{**models(water("cubic"))[1], "id": "b1"}, models(water("cubic"))[1]], sharing, conc, LIBS)   # 两个都是 b
            want, _ = make(one, base, x)
            e0, ref, again = energy_forces(c), energy_forces(want), energy_forces(want)
            t = time.perf_counter(); r = replace_module(c, f, n_model, model_dir=DIRS["b"][form]); dt = time.perf_counter() - t
            got = energy_forces(c)
            noise = np.abs(again[1] - ref[1]).max(); d = np.abs(got[1] - ref[1]).max()
            tol = 0 if sharing == "vectors" else 1e-5 * np.abs(ref[1]).max()   # 不走定点汇总时力是 float32 大小的不可重复
            check(d <= tol and abs(got[0] - ref[0]) <= 1e-9 * abs(ref[0]) + (0 if sharing == "vectors" else 1e-5) and np.abs(got[1] - e0[1]).max() > 1e-2,
                  f"{tag}: model a -> b, force off a fresh Context by {d:.1e} (repeat of the fresh one {noise:.1e}), energy {abs(got[0] - ref[0]):.1e}; {dt * 1e3:.0f} ms with the trial evaluation")
            replace_module(c, f, n_model, model_dir=DIRS["a"][form]); a = energy_forces(c)
            check(np.abs(a[1] - e0[1]).max() <= tol, f"{tag}: back to a: force off the first result by {np.abs(a[1] - e0[1]).max():.1e}")
            wrong = next(k for k in "xyv" if k != form)
            refused(lambda: replace_module(c, f, n_model, model_dir=DIRS["b"][wrong]), "form", f"{tag}, export of another form", lambda: (0, a[1]))
            if sharing == "vectors":
                g = json.loads(f.getModuleConfig(0)); same = lambda: energy_forces(c)  # noqa: E731
                refused(lambda: replace_module(c, f, 0, config={**g, "rcut_nm": g["rcut_nm"] * 0.9}), "contracts do not match", f"{tag}, edge builder with a shorter cutoff", same)
                # 动力学中途换成同一个模型:轨迹与不换逐位相同;换成 b:之后的力与从头用 b 的一致
                end = []
                for mode in ("plain", "same"):
                    q, qf = make(inst(False), base, x)
                    q.getIntegrator().step(100)
                    if mode == "same":
                        replace_module(q, qf, n_model, model_dir=DIRS["a"][form])
                    q.getIntegrator().step(100); end.append(q.getState(getPositions=True).getPositions(asNumpy=True)._value)
                check(np.array_equal(*end), f"{tag}: replacing by the same model at step 100 of 200: trajectory bitwise the same")
                replace_module(q, qf, n_model, model_dir=DIRS["b"][form]); q.getIntegrator().step(100)
                want.setPositions(q.getState(getPositions=True).getPositions(asNumpy=True)); u, v = energy_forces(q), energy_forces(want)
                check(np.abs(u[1] - v[1]).max() <= 1e-4 * np.abs(v[1]).max(), f"{tag}: 100 more steps with b: forces = a Context of b at the same coordinates to {np.abs(u[1] - v[1]).max():.1e} (largest {np.abs(v[1]).max():.0f})")
                if not conc:
                    replace_module(c, f, n_model, model_dir=DIRS["b"][form]); m0 = free_mb()
                    for _ in range(10):
                        replace_module(c, f, n_model, model_dir=DIRS["a"][form]); replace_module(c, f, n_model, model_dir=DIRS["b"][form])
                    m1 = free_mb(); check(m1 - m0 <= 20, f"{tag}: 20 more replacements: GPU memory in use {m0} -> {m1} MB")
            del c, f, want
print(CASE, "ALL PASS" if not fails else f"{fails} FAIL"); sys.exit(bool(fails))
