"""不同 cutoff 的模型共用一张边表(D3 / P4.5;docs/MODULE_DATAFLOW_DESIGN.md §12)。体系、判据同 2026-12-16_shared_edges/vcheck.py。
A = pair_mlp rcut 0.5(E 9000);B = 同一网络 rcut 0.4。own:B 自己的 edge_builder(0.4,E 5000);sup:B 从 A 的边表(0.5,E 9000)里挑边。
  P1 共用一张边表 + 一个反向实例:力、能量 = 各自筛边的两个图之和;P2 shared_edges 形式同样;P3 开并发与不开逐位相同
  N1 生产者 0.35 < 模型 0.4;N2 没声明 accepts_superset 的 0.4 模型接 0.5 的边表;N3 生产者 0.4 给 0.5 的模型:都拒绝
用法:cutoff_check.py <d3 dir> <out.json>"""
import os
import sys

D3, OUT = sys.argv[1], sys.argv[2]
SE = "<repo>/experiments/2026-12-16_shared_edges"
sys.argv = ["vcheck", "cubic", f"{SE}/x_compact", f"{SE}/v_shared", "-", "9000", "0.5", OUT]
exec(compile(open(f"{SE}/vcheck.py").read().split("\ns = system()\n")[0].replace("os.path.abspath(__file__)", f"'{SE}/x'"), "vcheck", "exec"))
import time  # noqa: E402


def fwd(s, rc, cap):
    return {"library": EB, "config": {"rcut_nm": rc, "capacity": cap, "edges": f"e{s}", "count": f"n{s}", "vectors": f"v{s}"},
            "outputs": [f"e{s}", f"n{s}", f"v{s}"], "produces_forces": False, "neighbor_lists": [{"name": "nl", "group_a": "all", "d_max": 0.5}]}


def mod(d, s, g=None):
    return {"library": JAX, "config": jcfg(d), "inputs": [f"e{s}", f"n{s}"] + ([f"v{s}"] if g else []), "outputs": [g] if g else []}


def back(s, cap, *g):
    return {"library": EB, "config": {"role": "backward", "capacity": cap, "edges": f"e{s}", "count": f"n{s}", "grads": list(g)},
            "inputs": [f"e{s}", f"n{s}", *g]}


def graph(group, mods, caps, grads=(), **kw):
    b = [{"name": n, "dtype": "float64", "count": 3 * c} for n, c in grads]
    for s, c in caps.items():
        b += [{"name": f"e{s}", "dtype": "int32", "count": 2 * c}, {"name": f"n{s}", "dtype": "int32", "count": 2},
              {"name": f"v{s}", "dtype": "float64", "count": 3 * c}]
    return {"force_group": group, "modules": mods, "shared_buffers": b, **kw}


A, OWN, SUP, SUPE = f"{SE}/v_shared", f"{D3}/b_own", f"{D3}/b_sup", f"{D3}/b_sup_edges"
share = lambda g, **k: graph(g, [fwd("a", .5, 9000), mod(A, "a", "ga"), mod(SUP, "a", "gb"), back("a", 9000, "ga", "gb")], {"a": 9000},  # noqa: E731
                             [("ga", 9000), ("gb", 9000)], **k)
insts = [graph(1, [fwd("a", .5, 9000), mod(A, "a", "ga"), back("a", 9000, "ga")], {"a": 9000}, [("ga", 9000)]),
         graph(2, [fwd("b", .4, 5000), mod(OWN, "b", "gb"), back("b", 5000, "gb")], {"b": 5000}, [("gb", 5000)]),
         share(3), share(4, concurrent_modules=True),
         graph(5, [fwd("a", .5, 9000), mod(SUPE, "a")], {"a": 9000}),
         graph(6, [fwd("b", .4, 5000), mod(OWN, "b", "gb"), back("b", 5000, "gb")], {"b": 5000}, [("gb", 5000)])]


def context(instances):
    s = system()
    for i in instances:
        attach(s, MANIFEST, i)
    c = mm.Context(s, mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    c.setPositions(POS)
    return c


ctx = context(insts)
grp = lambda g: (lambda st: (st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM))))(  # noqa: E731
    ctx.getState(getEnergy=True, getForces=True, groups={g}))
rel = lambda a, b: float(np.max(np.abs(a - b)) / np.max(np.abs(b)))  # noqa: E731
ref = np.load(f"{D3}/b_own/cpu_ref_cubic.npz")
for when in ("initial", "after 200 steps"):
    r = {k: grp(k) for k in range(1, 7)}
    if when == "initial":
        lim = 2 * max(rel(r[2][1], ref["F"]), rel(r[6][1], r[2][1]))
        elim = 2 * max(abs(r[2][0] - float(ref["E"])) / abs(float(ref["E"])), 7113 * np.finfo(float).eps)
        check(rel(r[2][1], ref["F"]) < 1e-5, f"rcut 0.4 model alone vs CPU reference: force {rel(r[2][1], ref['F']):.2e}, E {r[2][0]:.6f} (0.5 model: {r[1][0]:.6f})")
    F, E12 = r[1][1] + r[2][1], r[1][0] + r[2][0]
    check(rel(r[3][1], F) <= lim and abs(r[3][0] - E12) / abs(E12) <= elim, f"{when}: one edge list for both, force {rel(r[3][1], F):.2e} (limit {lim:.2e}), "
          f"energy {abs(r[3][0] - E12) / abs(E12):.1e} (limit {elim:.1e})")
    check(np.array_equal(r[3][1], r[4][1]) and r[3][0] == r[4][0], f"{when}: concurrent bitwise equal")
    check(rel(r[5][1], r[2][1]) <= lim and abs(r[5][0] - r[2][0]) / abs(r[2][0]) <= elim, f"{when}: shared_edges form, force {rel(r[5][1], r[2][1]):.2e}")
    ctx.getIntegrator().step(200)
del ctx


def refused(inst, needle, what):
    try:
        context([inst])
        check(False, f"{what}: accepted")
    except Exception as e:  # noqa: BLE001
        check(needle in str(e), f"{what}: {' / '.join(x.strip() for x in str(e).splitlines()[1:3])[:230]}")


g9 = [("g", 9000)]
refused(graph(1, [fwd("a", .35, 9000), mod(SUP, "a", "g"), back("a", 9000, "g")], {"a": 9000}, g9), "rcut_nm = 0.4", "producer 0.35, model 0.4")
refused(graph(1, [fwd("a", .5, 5000), mod(OWN, "a", "g"), back("a", 5000, "g")], {"a": 5000}, [("g", 5000)]), "rcut_nm = 0.4", "model that does not select, producer 0.5")
refused(graph(1, [fwd("a", .4, 9000), mod(A, "a", "g"), back("a", 9000, "g")], {"a": 9000}, g9), "rcut_nm = 0.5", "producer 0.4, model 0.5")
t = {}
two = [{**graph(1, [fwd("a", .5, 9000), fwd("b", .4, 5000), mod(A, "a", "ga"), mod(OWN, "b", "gb"), back("a", 9000, "ga"), back("b", 5000, "gb")],
                {"a": 9000, "b": 5000}, [("ga", 9000), ("gb", 5000)])}]
for name, i in (("two edge lists", two), ("one edge list", [share(1)])):
    ctx = context(i)
    ctx.getIntegrator().step(300)
    v = []
    for _ in range(5):
        ctx.getState(getEnergy=True)
        t0 = time.perf_counter()
        ctx.getIntegrator().step(1000)
        ctx.getState(getEnergy=True)
        v.append(time.perf_counter() - t0)
    t[name] = v
    del ctx
print("  ms/step (5 x 1000 steps):", {k: [round(x, 4) for x in v] for k, v in t.items()})
print("ALL PASS" if fails == 0 else f"{fails} FAIL")
sys.exit(1 if fails else 0)
