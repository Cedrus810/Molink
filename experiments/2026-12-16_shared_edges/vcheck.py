"""跨模块梯度传播冒烟(docs/MODULE_DATAFLOW_DESIGN.md §10;2026-12-16):经 module_graph 入口建
edge_builder(前向:边表 + 边向量)→ k 个 shared_vec 模型(各写 ∂E/∂vec)→ edge_builder(反向:汇总成力)。
对照 X = 按边压实(JAX 对坐标求导)。groups:X 1、V1(1 个模型)2、V2(2 个)3、X2 4、V2c(2 个,concurrent)5。
判据(不加兜底):V1 对 X、V2 对 2·X、V2c 对 V2 的相对力差 ≤ 2·max(X 对 CPU 参照, X2 对 X, X 重复求值对 X);
能量相对差 ≤ 2·max(X 对参照, X2 对 X、X 重复求值的能量相对差, n_edges·ε64)。参照给 "-" 时(MACE 没有 CPU 参照)去掉参照项,
n_edges 取容量 E。负向:反向实例少接一个梯度、模型缺边向量。
用法:vcheck.py <cubic|big> <X dir> <V dir> <cpu_ref npz 或 -> <E> <rcut> <out.json>"""
import json
import os
import sys

import numpy as np
import openmm as mm
import openmm.unit as u
import yaml

from molink.forces import attach

SYSTEM, XD, VD, REF, E, RC, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), float(sys.argv[6]), sys.argv[7]
JAX, EB, PJRT = os.environ["JAX_LIB"], os.environ["EB_LIB"], os.environ["MOLINK_PJRT_PLUGIN"]
H = os.path.dirname(os.path.abspath(__file__))
MANIFEST = yaml.safe_load(open("/home/ruigengji/molink/molink/forces/manifests/module_graph.yaml"))
if SYSTEM == "cubic":
    c = np.load("/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
    SYM, BOX = [str(x) for x in c["cubic/sym"]], c["cubic/box"]
    POS = np.load("/home/ruigengji/molink/experiments/2026-11-19_dpa4_openmm/inputs/cubic_pos.npy")
    NBC = 0.6
else:
    SYM = [str(s) for s in np.load(os.path.join(H, "big", "cfg.npz"))["big/sym"]]
    BOX, POS = np.load(os.path.join(H, "big", "big_box.npy")), np.load(os.path.join(H, "big", "big_pos.npy"))
    NBC = 0.5
N = len(SYM)
KJ, KJNM = u.kilojoule_per_mole, u.kilojoule_per_mole / u.nanometer
fails = 0


def check(ok, what):
    global fails
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}", flush=True)
    fails += 0 if ok else 1


def jcfg(d):
    return {"plugin": PJRT, "executable": os.path.join(d, "model.pjrt"), "meta": os.path.join(d, "meta.json")}


def x_inst(g):
    return {"force_group": g, "modules": [{"library": JAX, "config": jcfg(XD),
                                           "neighbor_lists": [{"name": "nl", "group_a": "all", "d_max": RC}]}]}


def v_inst(g, k, conc=False, grads_wired=None, vectors=True):
    grads = [f"gvec{q}" for q in range(k)]
    fwd = {"library": EB, "config": {"rcut_nm": RC, "capacity": E, "edges": "edges", "count": "ecount"},
           "outputs": ["edges", "ecount"], "produces_forces": False,
           "neighbor_lists": [{"name": "nl", "group_a": "all", "d_max": RC}]}
    if vectors:
        fwd["config"]["vectors"] = "vec"
        fwd["outputs"].append("vec")
    mods = [fwd] + [{"library": JAX, "config": jcfg(VD), "inputs": ["edges", "ecount", "vec"], "outputs": [gq]} for gq in grads]
    wired = grads if grads_wired is None else grads_wired
    mods.append({"library": EB, "config": {"role": "backward", "capacity": E, "edges": "edges", "count": "ecount", "grads": grads},
                 "inputs": ["edges", "ecount"] + wired})
    bufs = [{"name": "edges", "dtype": "int32", "count": 2 * E}, {"name": "ecount", "dtype": "int32", "count": 2},
            {"name": "vec", "dtype": "float64", "count": 3 * E}] + [{"name": gq, "dtype": "float64", "count": 3 * E} for gq in grads]
    return {"force_group": g, "concurrent_modules": conc, "modules": mods, "shared_buffers": bufs}


def system():
    s = mm.System()
    for x in SYM:
        s.addParticle({"H": 1.008, "O": 15.999}[x])
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(NBC)
    for _ in SYM:
        nb.addParticle(0.0, 0.1, 0.0)
    s.addForce(nb)
    return s


s = system()
attach(s, MANIFEST, x_inst(1))
iv = attach(s, MANIFEST, v_inst(2, 1))
attach(s, MANIFEST, v_inst(3, 2))
attach(s, MANIFEST, x_inst(4))
attach(s, MANIFEST, v_inst(5, 2, conc=True))
import molinkforce  # noqa: E402
print("module order of V2:", molinkforce.MOLINKForce.cast(s.getForce(iv[0] + 1)).getModuleOrder())
ctx = mm.Context(s, mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
ctx.setPositions(POS)


def grp(g):
    st = ctx.getState(getEnergy=True, getForces=True, groups={g})
    return st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM))


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


(ex, X), (e1, V1), (e2, V2), (ex2, X2), (e2c, V2c) = (grp(g) for g in (1, 2, 3, 4, 5))
exr, Xr = grp(1)
if REF != "-":
    ref = np.load(REF)
    e_ref, ee_ref, n_edges, e_cpu = rel(X, ref["F"]), abs(ex - float(ref["E"])) / abs(float(ref["E"])), int(ref["pairs"]), float(ref["E"])
else:  # 没有 CPU 参照(MACE):只用 X2 对 X、X 重复求值两项实测差;能量下限的边数取容量 E(边数的上界)
    e_ref, ee_ref, n_edges, e_cpu = 0.0, 0.0, E, None
lim = 2 * max(e_ref, rel(X2, X), rel(Xr, X))
elim = 2 * max(ee_ref, abs(ex2 - ex) / abs(ex), abs(exr - ex) / abs(ex), n_edges * np.finfo(float).eps)
r = {"X_vs_cpu_ref": e_ref if REF != "-" else None, "X2_vs_X": rel(X2, X), "Xrepeat_vs_X": rel(Xr, X), "V1_vs_X": rel(V1, X),
     "V2_vs_2X": rel(V2, 2 * X), "V2c_vs_V2": rel(V2c, V2), "limit": lim, "energy_limit": elim,
     "E": {"X": ex, "V1": e1, "V2": e2, "X2": ex2, "V2c": e2c, "cpu_ref": e_cpu}}
print(f"  X vs CPU reference {e_ref:.2e} ({'none' if REF == '-' else REF}); X2 vs X {r['X2_vs_X']:.2e}; X repeat {r['Xrepeat_vs_X']:.2e}")
check(r["V1_vs_X"] <= lim and abs(e1 - ex) / abs(ex) <= elim,
      f"V1 (one model, gradient through the shared vectors) vs X: force {r['V1_vs_X']:.2e}, energy {abs(e1 - ex) / abs(ex):.2e} (limits {lim:.2e} / {elim:.2e})")
check(r["V2_vs_2X"] <= lim and abs(e2 - 2 * ex) / abs(2 * ex) <= elim,
      f"V2 (two models, gradients summed) vs 2·X: force {r['V2_vs_2X']:.2e}, energy {abs(e2 - 2 * ex) / abs(2 * ex):.2e}")
check(r["V2c_vs_V2"] <= lim and abs(e2c - e2) / abs(e2) <= elim, f"V2 concurrent vs V2: force {r['V2c_vs_V2']:.2e}")
ctx.getIntegrator().step(200)
(ex, X), (e1, V1), (ex2, X2) = grp(1), grp(2), grp(4)
lim2 = max(lim, 2 * rel(X2, X))
check(rel(V1, X) <= lim2, f"after 200 steps: V1 vs X force {rel(V1, X):.2e} (limit {lim2:.2e}), energy {e1:.6f} vs {ex:.6f}")
del ctx


def refused(inst, needle, what):
    try:
        s2 = system()
        attach(s2, MANIFEST, inst)
        mm.Context(s2, mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
        check(False, f"{what}: accepted")
    except Exception as e:  # noqa: BLE001
        check(needle in str(e), f"{what}: {' / '.join(x.strip() for x in str(e).splitlines()[:3])[:260]}")


refused(v_inst(1, 2, grads_wired=["gvec0"]), "backward role", "backward instance wired to one of two gradients")
refused(v_inst(1, 1, vectors=False), "which no module writes", "models read 'vec' but the forward edge_builder writes none")
r["pass"] = fails == 0
json.dump(r, open(OUT, "w"), indent=1)
print("ALL PASS" if fails == 0 else f"{fails} FAIL")
sys.exit(1 if fails else 0)
