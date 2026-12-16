"""P4 共享边冒烟(docs/MODULE_DATAFLOW_DESIGN.md §8;2026-12-16):edge_builder(生产者,不给力)从邻居表挑出截断内的边,
经共享缓冲给一个或两个 jax_mlp(form shared_edges)用;对照是同一模型的按边压实形式(每个模型自己从候选对里挑边)。

体系:pair_mlp,cubic 水盒子 306 原子,周期;NonbondedForce(参数全 0,cutoff 0.6)只为让 OpenMM 建邻居表。CUDA mixed。
  X   一个 MOLINKForce:jax_mlp(x_compact,C = 46665,C2 = 9000)                                group 1
  Y   一个 MOLINKForce:[edge_builder(E = 9000), jax_mlp shared_edges(y_shared)]                 group 2
  Y2  一个 MOLINKForce:[edge_builder, jax_mlp shared, jax_mlp shared](两个模型共用一份边表)        group 3
  X2  与 X 相同的第二份(自己转换邻居表;量 X 自身的波动)                                            group 4
  Y2c 与 Y2 相同,setConcurrentModules(true)                                                       group 5
判据(按实测的波动,不另设常数):
  a. X 对导出时的 CPU float32 参照:相对力误差 e_ref(记录);
  b. Y 对 X、Y2 对 2·X、Y2c 对 Y2:相对力误差 ≤ 2·max(e_ref, X2 对 X)。依据:同一模型、同一精度下 Y 与 X 各自偏离 CPU 参照
     不超过 e,所以两者之差不超过 2e(三角不等式);X2 对 X 是两份独立转换邻居表(顺序不同)的实测差。能量同理,另加下限
     n_edges · ε64(double 求和换序的误差界;两种实测差都恰好为 0 时限值不能是 0——第二次运行 md 上能量差 1.96e-16、
     即一个末位,被限值 0 判 FAIL)。
     (2026-12-16 第一次运行用的是 1 倍,md 上 Y 对 X 3.32e-07 恰好等于限值、被判 FAIL:限值比判据依据紧,已改)
  重复求值:邻居表每次求值都重新转换,候选对顺序不固定(docs/NEIGHBOR_LIST_DESIGN.md §2.6),所以 X、Y 都不要求逐位相同,
     只记录是否相同、相对差是否在上面的限值内。
  c. 溢出:y_small(E = 5000 < 7113 条边)→ 第一次求值后 edge_builder 置溢出标记,jax_mlp 在下一次求值时报错(含 "exceeded")
  d. edge_builder 配置错误(不设 produces_forces false)→ create 报错
用法:check.py <plugin build> <jax_mlp.so> <edge_builder.so> <exp dir>
"""
import json
import os
import sys

import numpy as np
import openmm as mm
import openmm.unit as u

mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
import molinkforce  # noqa: E402

_, JAX_LIB, EB_LIB, HERE = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
PLUGIN = os.environ["MOLINK_PJRT_PLUGIN"]
PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
INPUTS = "/home/ruigengji/molink/experiments/2026-11-19_dpa4_openmm/inputs"
KJ, KJNM = u.kilojoule_per_mole, u.kilojoule_per_mole / u.nanometer
RC = 0.5
fails = 0
out = {}


def check(ok, what):
    global fails
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}", flush=True)
    fails += 0 if ok else 1


c = np.load(os.path.join(PHASEA, "cfg.npz"))
SYM = [str(x) for x in c["cubic/sym"]]
BOX = c["cubic/box"]
N = len(SYM)
POS = {"cubic": np.load(os.path.join(INPUTS, "cubic_pos.npy")), "md": np.load(os.path.join(INPUTS, "md_pos.npy"))}


def jax_cfg(model_dir):
    return json.dumps({"plugin": PLUGIN, "executable": os.path.join(model_dir, "model.pjrt"),
                       "meta": os.path.join(model_dir, "meta.json")})


def force_x(group):
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(JAX_LIB)
    f.setModuleConfig(jax_cfg(os.path.join(HERE, "x_compact")))
    f.addNeighborList("nl", list(range(N)), [], RC)
    f.setForceGroup(group)
    return f


def force_y(group, consumers=1, model="y_shared", cap=9000, flag=True, concurrent=False):
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(EB_LIB)
    f.setModuleConfig(json.dumps({"rcut_nm": RC, "capacity": cap, "edges": "edges", "count": "ecount"}))
    f.addNeighborList("nl", list(range(N)), [], RC)
    f.addSharedBuffer("edges", "int32", 2 * cap)
    f.addSharedBuffer("ecount", "int32", 2)
    f.addModuleOutput("edges", 0)
    f.addModuleOutput("ecount", 0)
    if flag:
        f.setModuleProducesForces(0, False)
    for _ in range(consumers):
        m = f.addModule(JAX_LIB, jax_cfg(os.path.join(HERE, model)))
        f.addModuleInput("edges", m)
        f.addModuleInput("ecount", m)
    f.setConcurrentModules(concurrent)
    f.setForceGroup(group)
    return f


def system(*forces):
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
    for f in forces:
        s.addForce(f)
    return s


def group(ctx, g):
    st = ctx.getState(getEnergy=True, getForces=True, groups={g})
    return st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM))


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


cuda = mm.Platform.getPlatformByName("CUDA")
print("a/b: shared edges vs per-model selection (CUDA mixed)")
s = system(force_x(1), force_y(2), force_y(3, consumers=2), force_x(4), force_y(5, consumers=2, concurrent=True))
ctx = mm.Context(s, mm.VerletIntegrator(0.0005), cuda, {"Precision": "mixed"})
print("  module order of Y2:", molinkforce.MOLINKForce.cast(s.getForce(3)).getModuleOrder())
for tag, pos in POS.items():
    ctx.setPositions(pos)
    ref = np.load(os.path.join(HERE, "x_compact", f"cpu_ref_{tag}.npz"))
    (ex, fx), (ey, fy), (ey2, fy2), (ex2, fx2), (ey2c, fy2c) = (group(ctx, g) for g in (1, 2, 3, 4, 5))
    e_ref, e_noise = rel(fx, ref["F"]), rel(fx2, fx)
    ee_ref, ee_noise = abs(ex - float(ref["E"])) / abs(float(ref["E"])), abs(ex2 - ex) / abs(ex)
    n_edges = int(ref["pairs"])
    lim, elim = 2 * max(e_ref, e_noise), max(2 * max(ee_ref, ee_noise), n_edges * np.finfo(np.float64).eps)
    r = {"X_vs_cpu_ref": e_ref, "X2_vs_X": e_noise, "Y_vs_X": rel(fy, fx), "Y2_vs_2X": rel(fy2, 2 * fx),
         "Y2c_vs_Y2": rel(fy2c, fy2), "E": {"X": ex, "Y": ey, "Y2": ey2, "X2": ex2, "Y2c": ey2c, "cpu_ref": float(ref["E"])}}
    out[tag] = r
    print(f"  {tag}: X vs CPU reference {e_ref:.2e} (energy {ee_ref:.2e}); X2 vs X {e_noise:.2e} (energy {ee_noise:.2e})")
    check(r["Y_vs_X"] <= lim and abs(ey - ex) / abs(ex) <= elim,
          f"{tag}: Y vs X force {r['Y_vs_X']:.2e}, energy {abs(ey - ex) / abs(ex):.2e} (limits {lim:.2e} / {elim:.2e})")
    check(r["Y2_vs_2X"] <= lim and abs(ey2 - 2 * ex) / abs(2 * ex) <= elim,
          f"{tag}: Y2 (two models, one edge list) vs 2·X force {r['Y2_vs_2X']:.2e}, energy {abs(ey2 - 2 * ex) / abs(2 * ex):.2e}")
    check(r["Y2c_vs_Y2"] <= lim and abs(ey2c - ey2) / abs(ey2) <= elim,
          f"{tag}: Y2 concurrent vs Y2 force {r['Y2c_vs_Y2']:.2e}, energy {abs(ey2c - ey2) / abs(ey2):.2e}")
    for g, (e0, f0) in ((1, (ex, fx)), (2, (ey, fy))):
        e1, f1 = group(ctx, g)
        bit = e1 == e0 and np.array_equal(f1, f0)
        r[f"repeat_bitwise_group{g}"] = bit
        check(bit or rel(f1, f0) <= lim, f"{tag}: group {g} repeat: bitwise {bit}, force {rel(f1, f0):.2e}")
ctx.getIntegrator().step(200)
(ex, fx), (ey, fy), (ex2, fx2) = (group(ctx, g) for g in (1, 2, 4))
lim = 2 * max(out["md"]["X_vs_cpu_ref"], out["cubic"]["X_vs_cpu_ref"], rel(fx2, fx))
check(rel(fy, fx) <= lim, f"after 200 steps: Y vs X force {rel(fy, fx):.2e} (limit {lim:.2e}), energy {ey:.6f} vs {ex:.6f}")
del ctx

print("c: edge overflow (E = 5000 < 7113 edges)")
ctx = mm.Context(system(force_y(1, model="y_small", cap=5000)), mm.VerletIntegrator(0.0005), cuda, {"Precision": "mixed"})
ctx.setPositions(POS["cubic"])
msg = ""
try:
    for _ in range(3):
        group(ctx, 1)
except Exception as e:  # noqa: BLE001
    msg = str(e)
check("exceeded" in msg, f"overflow reported: {msg.splitlines()[0][:160] if msg else 'no error'}")
del ctx

print("d: edge_builder without setModuleProducesForces(false)")
try:
    mm.Context(system(force_y(1, flag=False)), mm.VerletIntegrator(0.0005), cuda, {"Precision": "mixed"})
    check(False, "no error")
except Exception as e:  # noqa: BLE001
    check("setModuleProducesForces" in str(e), str(e).splitlines()[0][:200])

json.dump(out, open(os.path.join(os.environ.get("CHECK_OUT", HERE), "check.json"), "w"), indent=1)
print("ALL PASS" if fails == 0 else f"{fails} FAIL")
sys.exit(1 if fails else 0)
