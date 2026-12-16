"""fulda 5090 冒烟计时(2026-12-16):X1 一个按边压实模型 / Y1 edge_builder + 1 个 shared / X2 同一 Force 两个按边压实 /
X2c 同 X2 + concurrent(2026-12-16 补:把并发与共享分开)/ Y2 edge_builder + 2 个 shared / Y2c 同 Y2 + concurrent。
计时前在同一坐标下比 X2c 与 X2、X1 的力(写进 json 的 "check")。
V1 / V2 / V2c(2026-12-16,docs/MODULE_DATAFLOW_DESIGN.md §10):edge_builder(边表 + 边向量)→ 1 / 2 个 shared_vec 模型 →
edge_builder 反向;模型目录由环境变量 VDIR 给。每种一个 Context,交替 R 轮 × STEPS 步(Verlet 0.5 fs,CUDA mixed,
300 K),预热 200 步。拆分:换筛边实现 = X1 − Y1;跨模块共享(第二个模型的边际成本之差)= (X2 − X1) − (Y2 − Y1)。
用法:fbench.py <system cubic|big> <X dir> <Y dir> <E> <rcut> <steps> <rounds> <out.json>"""
import json
import os
import sys
import time

import numpy as np
import openmm as mm

mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
import molinkforce  # noqa: E402

SYSTEM, XD, YD, E, RC, STEPS, ROUNDS, OUT = (sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]),
                                              int(sys.argv[6]), int(sys.argv[7]), sys.argv[8])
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


def jcfg(d):
    return json.dumps({"plugin": PJRT, "executable": os.path.join(d, "model.pjrt"), "meta": os.path.join(d, "meta.json")})


def make(kind):
    s = mm.System()
    for x in SYM:
        s.addParticle({"H": 1.008, "O": 15.999}.get(x, 12.0))
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(NBC)
    for _ in SYM:
        nb.addParticle(0.0, 0.1, 0.0)
    s.addForce(nb)
    f = molinkforce.MOLINKForce("abi.module")
    if kind.startswith("V"):
        k = 1 if kind == "V1" else 2
        f.setModuleLibrary(EB)
        f.setModuleConfig(json.dumps({"rcut_nm": RC, "capacity": E, "edges": "edges", "count": "ecount", "vectors": "vec"}))
        f.addNeighborList("nl", list(range(N)), [], RC)
        for nm, dt, cnt in [("edges", "int32", 2 * E), ("ecount", "int32", 2), ("vec", "float64", 3 * E)] + \
                [(f"g{q}", "float64", 3 * E) for q in range(k)]:
            f.addSharedBuffer(nm, dt, cnt)
        for nm in ("edges", "ecount", "vec"):
            f.addModuleOutput(nm, 0)
        f.setModuleProducesForces(0, False)
        for q in range(k):
            m = f.addModule(JAX, jcfg(os.environ["VDIR"]))
            for nm in ("edges", "ecount", "vec"):
                f.addModuleInput(nm, m)
            f.addModuleOutput(f"g{q}", m)
        m = f.addModule(EB, json.dumps({"role": "backward", "capacity": E, "edges": "edges", "count": "ecount",
                                        "grads": [f"g{q}" for q in range(k)]}))
        for nm in ["edges", "ecount"] + [f"g{q}" for q in range(k)]:
            f.addModuleInput(nm, m)
        f.setConcurrentModules(kind == "V2c")
    elif kind.startswith("X"):
        f.setModuleLibrary(JAX)
        f.setModuleConfig(jcfg(XD))
        f.addNeighborList("nl", list(range(N)), [], RC)
        if kind in ("X2", "X2c"):
            m = f.addModule(JAX, jcfg(XD))
            f.addNeighborList("nl", list(range(N)), [], RC, m)
            f.setConcurrentModules(kind == "X2c")
    else:
        f.setModuleLibrary(EB)
        f.setModuleConfig(json.dumps({"rcut_nm": RC, "capacity": E, "edges": "edges", "count": "ecount"}))
        f.addNeighborList("nl", list(range(N)), [], RC)
        f.addSharedBuffer("edges", "int32", 2 * E)
        f.addSharedBuffer("ecount", "int32", 2)
        f.addModuleOutput("edges", 0)
        f.addModuleOutput("ecount", 0)
        f.setModuleProducesForces(0, False)
        for _ in range(1 if kind == "Y1" else 2):
            m = f.addModule(JAX, jcfg(YD))
            f.addModuleInput("edges", m)
            f.addModuleInput("ecount", m)
        f.setConcurrentModules(kind == "Y2c")
    s.addForce(f)
    ctx = mm.Context(s, mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPositions(POS)
    st = ctx.getState(getForces=True)
    FORCES[kind] = np.asarray(st.getForces(asNumpy=True)._value)
    ctx.setVelocitiesToTemperature(300.0, 1)
    ctx.getIntegrator().step(200)
    ctx.getState(getEnergy=True)
    return ctx


FORCES = {}
kinds = sys.argv[9].split(",") if len(sys.argv) > 9 else ["X1", "Y1", "X2", "Y2", "Y2c"]
ctxs = {k: make(k) for k in kinds}


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


check = {}
if "X2c" in FORCES and "X2" in FORCES and "X1" in FORCES:
    check = {"X2c_vs_X2": rel(FORCES["X2c"], FORCES["X2"]), "X2_vs_2X1": rel(FORCES["X2"], 2 * FORCES["X1"])}
    check["limit"] = 2 * check["X2_vs_2X1"]
    check["pass"] = check["X2c_vs_X2"] <= check["limit"]
    print("check", json.dumps(check))
res = {"system": SYSTEM, "X": XD, "Y": YD, "steps": STEPS, "rounds": ROUNDS, "check": check,
       "ms_per_step": {k: [] for k in kinds}}
for _ in range(ROUNDS):
    for k in kinds:
        t0 = time.perf_counter()
        ctxs[k].getIntegrator().step(STEPS)
        ctxs[k].getState(getEnergy=True)
        res["ms_per_step"][k].append(1e3 * (time.perf_counter() - t0) / STEPS)
med = {k: float(np.median(v)) for k, v in res["ms_per_step"].items()}
res["median"] = med
res["split"] = {"selection_implementation_X1_minus_Y1": med["X1"] - med["Y1"],
                "sharing_second_model_(X2-X1)-(Y2-Y1)": (med["X2"] - med["X1"]) - (med["Y2"] - med["Y1"]),
                "concurrency_Y2_minus_Y2c": med["Y2"] - med["Y2c"]}
if "V1" in med:
    res["split"]["vector_path_one_model_V1_minus_Y1"] = med["V1"] - med.get("Y1", float("nan"))
    res["split"]["vector_path_two_models_V2c_minus_X2c"] = med["V2c"] - med.get("X2c", float("nan"))
if "X2c" in med:
    res["split"]["concurrency_without_sharing_X2_minus_X2c"] = med["X2"] - med["X2c"]
    res["split"]["sharing_with_concurrency_X2c_minus_Y2c"] = med["X2c"] - med["Y2c"]
for k, v in res["ms_per_step"].items():
    print(f"{k:4s} ms/step: " + " ".join(f"{x:.4f}" for x in v) + f"   median {med[k]:.4f}")
print(json.dumps(res["split"], indent=1))
json.dump(res, open(OUT, "w"), indent=1)
