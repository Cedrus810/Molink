"""fulda 5090:共享边 vs 各自挑边的正确性(2026-12-16;同 ../check.py 的判据,换成参数化的体系与模型)。
  X 按边压实模型(group 1)、Y = edge_builder + 1 个 shared 模型(2)、Y2 = edge_builder + 2 个(3)、X2 = 第二份 X(4)、
  Y2c = Y2 + concurrent(5)。判据:相对力差 ≤ 2·max(e_ref, X2 对 X, X 重复求值对 X, ε32·√n_edges)。
  e_ref = X 对导出时 CPU float32 参照(有参照文件时);ε32·√n_edges 是 float32 求和换序的随机游走量级(没有参照时兜底)。
用法:fcheck.py <system cubic|big> <X dir> <Y dir> <cpu_ref npz 或 -> <E> <rcut> <tag> <out.json>"""
import json
import os
import sys

import numpy as np
import openmm as mm
import openmm.unit as u

mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
import molinkforce  # noqa: E402

SYSTEM, XD, YD, REF, E, RC, TAG, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), float(sys.argv[6]), sys.argv[7], sys.argv[8]
JAX, EB, PJRT = os.environ["JAX_LIB"], os.environ["EB_LIB"], os.environ["MOLINK_PJRT_PLUGIN"]
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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


def jcfg(d):
    return json.dumps({"plugin": PJRT, "executable": os.path.join(d, "model.pjrt"), "meta": os.path.join(d, "meta.json")})


def fx(g):
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(JAX)
    f.setModuleConfig(jcfg(XD))
    f.addNeighborList("nl", list(range(N)), [], RC)
    f.setForceGroup(g)
    return f


def fy(g, k, conc=False):
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(EB)
    f.setModuleConfig(json.dumps({"rcut_nm": RC, "capacity": E, "edges": "edges", "count": "ecount"}))
    f.addNeighborList("nl", list(range(N)), [], RC)
    f.addSharedBuffer("edges", "int32", 2 * E)
    f.addSharedBuffer("ecount", "int32", 2)
    f.addModuleOutput("edges", 0)
    f.addModuleOutput("ecount", 0)
    f.setModuleProducesForces(0, False)
    for _ in range(k):
        m = f.addModule(JAX, jcfg(YD))
        f.addModuleInput("edges", m)
        f.addModuleInput("ecount", m)
    f.setConcurrentModules(conc)
    f.setForceGroup(g)
    return f


s = mm.System()
for x in SYM:
    s.addParticle({"H": 1.008, "O": 15.999, "C": 12.011, "N": 14.007}.get(x, 12.0))
s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
nb = mm.NonbondedForce()
nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
nb.setCutoffDistance(NBC)
for _ in SYM:
    nb.addParticle(0.0, 0.1, 0.0)
s.addForce(nb)
for f in (fx(1), fy(2, 1), fy(3, 2), fx(4), fy(5, 2, True)):
    s.addForce(f)
ctx = mm.Context(s, mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
ctx.setPositions(POS)


def grp(g):
    st = ctx.getState(getEnergy=True, getForces=True, groups={g})
    return st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM))


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


(ex, X), (ey, Y), (ey2, Y2), (ex2, X2), (ey2c, Y2c) = (grp(g) for g in (1, 2, 3, 4, 5))
exr, Xr = grp(1)
n_edges = None
r = {"tag": TAG, "X2_vs_X": rel(X2, X), "Xrepeat_vs_X": rel(Xr, X)}
if REF != "-":
    ref = np.load(REF)
    r["X_vs_cpu_ref"] = rel(X, ref["F"])
    n_edges = int(ref["pairs"])
floor = np.finfo(np.float32).eps * np.sqrt(n_edges or E)
lim = 2 * max(r.get("X_vs_cpu_ref", 0.0), r["X2_vs_X"], r["Xrepeat_vs_X"], floor)
r.update({"Y_vs_X": rel(Y, X), "Y2_vs_2X": rel(Y2, 2 * X), "Y2c_vs_Y2": rel(Y2c, Y2), "limit": lim,
          "E": {"X": ex, "Y": ey, "Y2": ey2, "X2": ex2, "Y2c": ey2c}})
ok = r["Y_vs_X"] <= lim and r["Y2_vs_2X"] <= lim and r["Y2c_vs_Y2"] <= lim
r["pass"] = bool(ok)
print(json.dumps(r, indent=1))
json.dump(r, open(OUT, "w"), indent=1)
sys.exit(0 if ok else 1)
