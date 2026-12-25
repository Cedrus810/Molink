"""P14 的 GPU 验收(docs/DESIGN_2026-12-23_MODULE_LIFECYCLE.md)。check.py <state|identity|run|batch>
state:有内部状态的模块(ema/)的存取、替换时迁移、试算与求值不留痕迹;identity:两个 Context 共用一个 System;run:`molink run` 按步号换模型 + 有状态的模块,续跑;
batch:换过模型之后按批算(openmm_dev_cueq)。"""
import copy, json, os, shutil, sys  # noqa: E401
CASE = sys.argv.pop(1)
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, openmm as mm, openmm.unit as u  # noqa: E401,E402
from common import DIRS, MF, X, attach, box200, config, energy_forces, make, molinkforce, probe, water  # noqa: E402
from molink import compose  # noqa: E402
from molink.forces import lifecycle  # noqa: E402
from molink.forces.replace import ReplaceError, replace_module  # noqa: E402
from molink.forces.states import States  # noqa: E402
graph_dirs = lambda m: list(DIRS[m].values())  # noqa: E731
fails, PROP, EMA = 0, {"Precision": "mixed", "DeterministicForces": "true"}, f"{H}/ema/build/libmolink_ema.so"


def check(ok, what):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)


def ema(k=50.0, **kw):
    return {"library": EMA, "config": {"k": k, **kw}}


def walk(c, seeds):
    """依次在几个构型上求值(每次求值都进模块的历史),返回能量"""
    out = []
    for s in seeds:
        c.setPositions(X + np.random.default_rng(s).normal(0, 0.01, X.shape)); out.append(energy_forces(c)[0])
    return out


if CASE == "state":
    for plat in ("CUDA", "Reference"):
        new = lambda **kw: make({"modules": [probe("f64", 5.0), ema(**kw)]}, box200, X, plat)  # noqa: E731,B023
        c, f = new(); walk(c, range(5)); data = lifecycle.save(c); want = walk(c, range(5, 9))
        d, _ = new(); lifecycle.load(d, data); got = walk(d, range(5, 9)); e, _ = new(); without = walk(e, range(5, 9))
        check(got == want and without != want, f"{plat}: state saved after 5 evaluations and loaded into a new Context ({len(data)} bytes): the next 4 energies are bitwise the same (without it off by {abs(without[0] - want[0]):.1f})")

        def pair():   # 两个历史相同的 Context,换的是第一个
            r = [new() for _ in range(2)]
            [walk(q, range(5)) for q, _f in r]
            return r
        (a, fa), (b, _fb) = pair()
        r = replace_module(a, fa, 1, config={"k": 100.0}); replace_module(a, fa, 1, config={"k": 50.0})
        check(walk(a, range(5, 9)) == walk(b, range(5, 9)) and r["state"] == "ema/2" and r["generation"] == 2, f"{plat}: replaced there and back: the history went along and the trial evaluations left no trace")
        (a, fa), (b, _fb) = pair(); replace_module(a, fa, 1, config={"k": 50.0}, state="fresh"); n, _ = new()
        check(walk(a, range(5, 9)) == walk(n, range(5, 9)), f"{plat}: state=\"fresh\" = a new module")
        old = make({"modules": [probe("f64", 5.0), ema(save_as="ema/1")]}, box200, X, plat); walk(old[0], range(5))
        r = replace_module(old[0], old[1], 1, config={"k": 50.0})
        check(r["state"] == "ema/1" and old[1].getModuleStateFormat(old[0], 1) == "ema/2", f"{plat}: an older state format is converted by the new module")
        (a, fa), (b, _fb) = pair()
        for cfg, msg in (({"k": 50.0, "refuse": True}, "does not take the state"), ({"k": 1e308}, "old one is back")):
            a.setPositions(X * 1.5)
            try:
                replace_module(a, fa, 1, config=cfg); check(False, f"{plat}: no error for {cfg}")
            except ReplaceError as e:
                check(msg in str(e), f"{plat}: refused: {str(e)[:150]}")
        check(walk(a, range(5, 9)) == walk(b, range(5, 9)), f"{plat}: after two refusals the old module goes on with its own history")
        (a, fa), (b, _fb) = pair(); s = States(a, [{}]); s.evaluate(); s.evaluate_frames([X, X * 1.1])
        check(walk(a, range(5, 9)) == walk(b, range(5, 9)), f"{plat}: States.evaluate / evaluate_frames leave no trace in the history")
elif CASE == "identity":
    from molink.forces.loaded import loaded_identity
    for plat in ("CUDA", "Reference"):
        c, f = make({"modules": [probe("f64", 5.0)]}, box200, X, plat); s = c.getSystem()
        d = mm.Context(s, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName(plat), PROP if plat == "CUDA" else {}); d.setPositions(X); before = energy_forces(d)
        lib = f.getModuleLibrary(0); other = lib.replace("_f64", "_f64_copy")
        r = replace_module(c, f, 0, config={"eps": 8.0, "rc": 1.0}); i, j = (lifecycle.identity(f, q, 0) for q in (c, d))
        check(json.loads(i["config"])["eps"] == 8.0 and json.loads(j["config"])["eps"] == 5.0 and (i["generation"], j["generation"]) == (2, 1) and json.loads(f.getModuleConfig(0))["eps"] == 8.0,
              f"{plat}: replaced in one of two Contexts of a System: each reports what it runs (the Force itself says eps 8 for both)")
        try:
            replace_module(d, f, 0, config={"eps": 1e308, "rc": 1.0}); check(False, "no error")
        except ReplaceError:
            after = energy_forces(d)
            check(after[0] == before[0] and np.array_equal(after[1], before[1]) and lifecycle.identity(f, d, 0)["generation"] == 3, f"{plat}: a failed replacement in the other one goes back to its own module, bitwise")
        check(loaded_identity(d)["forces"][0]["modules"][0]["library"] == lib, f"{plat}: loaded_identity reads the Context")
elif CASE == "run":
    from molink.cli import main
    import types
    W = f"{H}/out/run"; shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
    x, box = config("cubic")[2], np.asarray([[v._value for v in q] for q in water("cubic").getDefaultPeriodicBoxVectors()])
    mod = types.ModuleType("l_driver"); sys.modules["l_driver"] = mod
    mod.driver = lambda m, i: {"system": water("cubic"), "positions": 10 * x * u.angstrom, "box": 10 * box * u.angstrom, "integrator": mm.VerletIntegrator(5e-4), "platform": "CUDA", "properties": PROP, "temperature": 300.0, "seed": 7}
    A, B = graph_dirs("a"), graph_dirs("b")

    def run(out, n, rep, with_ema=True):
        comps = [{"id": "ml", "manifest": "jax_mlp", "instance": {"periodic": True, "model_dirs": A, "force_group": 5}}]
        if with_ema:
            comps.append({"id": "ema", "manifest": "module_graph", "instance": {"modules": [ema()], "force_group": 6}})
        json.dump({"molink_compose": 1, "execution": {"edge_sharing": "vectors", "concurrency": False}, "components": comps, "schedule": {"report": 10, "save": 20}, **({"replace": rep} if rep else {})}, open(f"{W}/{out}.json", "w"))
        return main(["run", "--manifest", f"{compose.MANIFESTS}/compose.yaml", "--instance", f"{W}/{out}.json", "--driver", "l_driver:driver", "--total-steps", str(n), "--out", f"{W}/{out}"])
    ab, ba = {"at": 30, "component": "ml", "model_dirs": B}, {"at": 60, "component": "ml", "model_dirs": A}
    rc = [run("one", 80, [ab, ba]), run("cut", 20, [ab]), run("cut", 40, [ab]), run("cut", 80, [ba, ab]), run("plain", 80, None)]
    t = {k: np.array([[float(v or 0) for v in r.split(",")] for r in open(f"{W}/{k}/energies.csv").read().splitlines()[1:]]) for k in ("one", "cut", "plain")}
    d = np.abs(t["one"] - t["cut"])[:, 2:5].max(1)
    check(rc == [0] * 5 and t["one"].shape == t["cut"].shape == (8, 6) and d.max() <= 1e-9 * np.abs(t["one"][:, 2]).max(), f"80 steps with replacements at 30 and 60, a module with a history, against 20 + 40 + 80 (the second replacement added on resume): energies differ by {d.max():.1e} kJ/mol")
    st, ev = json.load(open(f"{W}/cut/state.json")), [r for r in open(f"{W}/cut/events.csv").read().splitlines() if ",replace," in r]
    check([r["at"] for r in st["replaced"]] == [30, 60] and st["modules"] == "modules_80.npz" and len(ev) == 2 and np.abs(t["one"] - t["plain"])[3:, 2].min() > 1e-3 and np.abs(t["one"][:3] - t["plain"][:3]).max() <= 1e-9 * np.abs(t["one"][:, 2]).max(), f"state.json records {[(r['at'], os.path.basename(r['model_dir'])) for r in st['replaced']]} and {st['modules']}; the run without replacements is the same up to step 30 and differs after")
    files = lambda: {f: open(f"{W}/cut/{f}", "rb").read() for f in sorted(os.listdir(f"{W}/cut"))}  # noqa: E731
    was = files()
    check([run("cut", 100, [ab]), run("cut", 100, [{**ab, "at": 35}, ba]), run("cut", 100, None), run("cut", 100, [ab, ba], False)] == [1] * 4 and files() == was, "resume refused, files untouched: a past replacement removed, moved, all removed, the module with a history gone")
    check(run("bad", 20, [{"at": 10, "component": "ml", "model_dirs": [graph_dirs("b")[0].replace("_x_", "_none_")]}]) != 0 and not os.path.exists(f"{W}/bad/energies.csv"), "a replacement that cannot fit is refused before the run starts")
else:
    import jax
    print("jax", jax.devices(), flush=True)
    s = water("cubic"); x = config("cubic")[2]
    compose.attach({"molink_compose": 1, "execution": {"edge_sharing": "none", "concurrency": False}, "components": [
        {"id": "a", "manifest": "jax_mlp", "instance": {"periodic": True, "model_dirs": graph_dirs("a"), "force_group": 5}}]}, s, log=lambda q: None)
    ctx = [mm.Context(s, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName("CUDA"), PROP) for _ in range(2)]; [c.setPositions(x) for c in ctx]
    f = next(molinkforce.MOLINKForce.cast(q) for q in s.getForces() if molinkforce.MOLINKForce.isinstance(q))
    box = np.asarray([[v._value for v in q] for q in s.getDefaultPeriodicBoxVectors()]); P = np.array([x + np.random.default_rng(k).normal(0, 0.002, x.shape) for k in range(6)]); B = np.broadcast_to(box, (6, 3, 3))
    one = [States(c, [{}]) for c in ctx]; many = [States(c, [{}], batch=4) for c in ctx]
    off = lambda: [float(np.abs(m.evaluate_frames(P, B)["energies"] - o.evaluate_frames(P, B)["energies"]).max()) for m, o in zip(many, one)]  # noqa: E731
    d0, e0 = off(), one[0].evaluate_frames(P, B)["energies"]
    form = next(d for d in graph_dirs("b") if json.load(open(f"{d}/meta.json"))["form"] == "edges")
    replace_module(ctx[0], f, 0, model_dir=form); d1, e1 = off(), one[0].evaluate_frames(P, B)["energies"]
    check(max(d0 + d1) <= 1e-9 * np.abs(e0).max() and np.abs(e1 - e0).min() > 1, f"model replaced in one of two Contexts, the same States objects: batched - one by one {max(d0):.0e} before, {d1[0]:.0e} (replaced) and {d1[1]:.0e} (not) after; the energy changed by {np.abs(e1 - e0).min():.0f}")
    q = many[0].evaluate_frames(10 * P * u.angstrom, 10 * B * u.angstrom)["energies"]
    check(np.abs(q - e1).max() <= 1e-4, f"positions and boxes in angstrom: off by {np.abs(q - e1).max():.1e} (float32 rounding of the coordinates)")
print(CASE, "ALL PASS" if not fails else f"{fails} FAIL"); sys.exit(bool(fails))
