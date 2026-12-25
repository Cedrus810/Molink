"""共享边数据的同源与梯度契约(docs/MODULE_DATAFLOW_DESIGN.md §11;复核 2026-12-22)。体系同 vcheck.py(pair_mlp,cubic 水 306 原子)。
边表 A(rcut 0.5)与 B(rcut 0.4)容量相同;模型按 0.5 导出。经 module_graph 入口建图,每个错接各建一个 Context:
  C1 edges_A, count_A, vec_B      C2 edges_A, count_B, vec_A      C3 模型读 A,梯度交给读 B 的反向实例
  C4 梯度没有反向实例读(力丢失)  C5 梯度被两个反向实例读(力翻倍)  C6 shared_edges 模型读 edges_A, count_B
正常:P1 一个模型;P2 同一个 Force 里两套边表(都是 0.5)各接自己的模型与反向实例。
用法:provenance_check.py old|new <out.json>   old = 旧构建,只记录是否被接受、力差多少;new = 错接必须在建 Context 时被拒绝。
环境变量 JAX_LIB、EB_LIB、MOLINK_PJRT_PLUGIN。"""
import json
import os
import sys

import numpy as np
import openmm as mm
import openmm.unit as u
import yaml

from molink.forces import attach

MODE, OUT = sys.argv[1], sys.argv[2]
assert MODE in ("old", "new")
JAX, EB, PJRT = os.environ["JAX_LIB"], os.environ["EB_LIB"], os.environ["MOLINK_PJRT_PLUGIN"]
D = "<repo>/experiments/2026-12-16_shared_edges"
MANIFEST = yaml.safe_load(open("<repo>/molink/forces/manifests/module_graph.yaml"))
c = np.load("<home>/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
SYM, BOX = [str(x) for x in c["cubic/sym"]], c["cubic/box"]
POS = np.load("<repo>/experiments/2026-11-19_dpa4_openmm/inputs/cubic_pos.npy")
REF = np.load(os.path.join(D, "x_compact", "cpu_ref_cubic.npz"))
E = 9000
KJ, KJNM = u.kilojoule_per_mole, u.kilojoule_per_mole / u.nanometer
fails, out = 0, {"mode": MODE, "jax": JAX, "edge_builder": EB}


def check(ok, what):
    global fails
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}", flush=True)
    fails += 0 if ok else 1


def jcfg(d):
    return {"plugin": PJRT, "executable": f"{D}/{d}/model.pjrt", "meta": f"{D}/{d}/meta.json"}


def fwd(s, rcut):
    return {"library": EB, "config": {"rcut_nm": rcut, "capacity": E, "edges": f"edges{s}", "count": f"count{s}", "vectors": f"vec{s}"},
            "outputs": [f"edges{s}", f"count{s}", f"vec{s}"], "produces_forces": False,
            "neighbor_lists": [{"name": "nl", "group_a": "all", "d_max": 0.5}]}


def model(e, n, v, g):
    return {"library": JAX, "config": jcfg("v_shared"), "inputs": [f"edges{e}", f"count{n}", f"vec{v}"], "outputs": [g]}


def back(s, *grads):
    return {"library": EB, "config": {"role": "backward", "capacity": E, "edges": f"edges{s}", "count": f"count{s}", "grads": list(grads)},
            "inputs": [f"edges{s}", f"count{s}", *grads]}


def graph(mods, grads=(), sets="A"):
    bufs = [{"name": n, "dtype": "float64", "count": 3 * E} for n in grads]
    for s in sets:
        bufs += [{"name": f"edges{s}", "dtype": "int32", "count": 2 * E}, {"name": f"count{s}", "dtype": "int32", "count": 2},
                 {"name": f"vec{s}", "dtype": "float64", "count": 3 * E}]
    return {"force_group": 1, "modules": mods, "shared_buffers": bufs}


def evaluate(inst):
    s = mm.System()
    for x in SYM:
        s.addParticle({"H": 1.008, "O": 15.999}[x])
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(0.6)
    for _ in SYM:
        nb.addParticle(0.0, 0.1, 0.0)
    s.addForce(nb)
    attach(s, MANIFEST, inst)
    ctx = mm.Context(s, mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPositions(POS)
    st = ctx.getState(getEnergy=True, getForces=True, groups={1})
    return st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM))


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


x = {"modules": [{"library": JAX, "config": jcfg("x_compact"), "neighbor_lists": [{"name": "nl", "group_a": "all", "d_max": 0.5}]}],
     "force_group": 1}
(ex, X), (ex2, X2) = evaluate(x), evaluate(x)
lim = 2 * max(rel(X, REF["F"]), rel(X2, X))   # 同 vcheck.py:实测噪声的 2 倍
print(f"reference X: E = {ex:.6f}, max|F| = {np.max(np.abs(X)):.2f}, force limit {lim:.2e}")

GOOD = {
    "P1 one model": (graph([fwd("A", .5), model("A", "A", "A", "g"), back("A", "g")], ["g"]), 1),
    "P2 two edge sets, each with its own model and backward": (
        graph([fwd("A", .5), fwd("B", .5), model("A", "A", "A", "g"), model("B", "B", "B", "h"), back("A", "g"), back("B", "h")],
              ["g", "h"], "AB"), 2)}
for name, (inst, k) in GOOD.items():
    e, F = evaluate(inst)
    out[name] = {"force_rel": rel(F, k * X), "E": e}
    check(rel(F, k * X) <= lim, f"{name}: force vs {k}·X {rel(F, k * X):.2e} (limit {lim:.2e}), E {e:.6f} vs {k * ex:.6f}")

AB = [fwd("A", .5), fwd("B", .4)]
BAD = {  # name -> (instance, 新构建的报错里必须出现的字样)
    "C1 edges_A count_A vec_B": (graph(AB + [model("A", "A", "B", "g"), back("A", "g")], ["g"], "AB"), "edge_set = edgesA"),
    "C2 edges_A count_B vec_A": (graph(AB + [model("A", "B", "A", "g"), back("A", "g")], ["g"], "AB"), "edge_set = edgesA"),
    "C3 gradient over A reduced on edges_B": (graph(AB + [model("A", "A", "A", "g"), back("B", "g")], ["g"], "AB"), "edge_set = edgesB"),
    "C4 gradient not reduced": (graph([fwd("A", .5), model("A", "A", "A", "g")], ["g"]), "reduced by 0 modules"),
    "C5 gradient reduced twice": (graph([fwd("A", .5), model("A", "A", "A", "g"), back("A", "g"), back("A", "g")], ["g"]),
                                  "reduced by 2 modules"),
    "C6 shared_edges model, edges_A count_B": (
        graph(AB + [{"library": JAX, "config": jcfg("y_shared"), "inputs": ["edgesA", "countB"]}], [], "AB"), "edge_set = edgesA")}
for name, (inst, needle) in BAD.items():
    try:
        e, F = evaluate(inst)
        r = {"accepted": True, "E": e, "dE": e - ex, "force_rel": rel(F, X)}
        msg = f"ACCEPTED, no error; E {e:.6f} (X {ex:.6f}), force differs from X by {rel(F, X):.2e} of max|F|"
    except Exception as err:  # noqa: BLE001
        r = {"accepted": False, "error": str(err)}
        msg = "refused: " + " / ".join(t.strip() for t in str(err).splitlines()[1:3])[:330]
    out[name] = r
    if MODE == "old":
        print(f"  [{'----'}] {name}: {msg}", flush=True)
    else:
        check(not r["accepted"] and needle in r["error"], f"{name}: {msg}")
out["pass"] = fails == 0
json.dump(out, open(OUT, "w"), indent=1)
print("ALL PASS" if fails == 0 else f"{fails} FAIL")
sys.exit(1 if fails else 0)
