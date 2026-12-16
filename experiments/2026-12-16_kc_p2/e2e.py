"""P2.1 / P2.2 / P2.5 真 OpenMM 端到端(2026-12-16;用户对 P2.1–P2.5 说"开干",之后"继续干干完")。

同一个 System 里挂两个 kernelcraft_region(molink.forces.attach):
  A  group 1:cse 关(每个算子单独发射),同之前的计划
  B  group 2:cse = true(cv_group,同一 CV 只算一次)+ memory = "arena" + plan_cache = true
算子:八种 CV 各两个以上消费者 + 一张 2D 表(与 test_cv_group._mixed_ops 同构,换成本体系的原子号)。
判据:A 与 B 都在模块里用 fp64 算、输出 float32 力。能量相对 1e-10;力 max|ΔF| ≤ 1e-6·max|F|(同
experiments/2026-12-16_kc_molink_entry/check.py:float32 力单个分量舍入 ≤ 2^-24 ≈ 6e-8 相对)。
检查点:初态、两边同时换表之后、200 步动力学之后(两个力都参与动力学);第二次 attach B 时计划缓存命中。
计时:各自单独一个 Context(只有 A 或只有 B),交替 5 轮,每轮 STEPS 步。
用法:python e2e.py <module.so> <out dir> <steps>"""
import copy
import json
import os
import sys
import time

import numpy as np
import openmm as mm
import openmm.unit as u
import yaml

sys.path.insert(0, "/home/ruigengji/molink/compiler")
sys.path.insert(0, "/home/ruigengji/molink")
from kernelcraft.runtime.table_spline import n_coefficients  # noqa: E402
from molink.forces import attach  # noqa: E402
from molink.runtime import commit_checks  # noqa: E402

MOD, OUT, STEPS = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(OUT, exist_ok=True)
MAN = yaml.safe_load(open("/home/ruigengji/molink/molink/forces/manifests/kernelcraft_region.yaml"))
rng = np.random.default_rng(11)
N, L = 64, 2.4
m = int(np.ceil(N ** (1 / 3)))
pos = np.array([[(i % m), (i // m) % m, i // (m * m)] for i in range(N)], dtype=float) * (L / m) + 0.1
pos += rng.normal(scale=0.03, size=pos.shape)
G = list(range(0, 16))
ref = pos[G] + rng.normal(scale=0.05, size=(16, 3))
dirv = rng.normal(size=(16, 3)) * 0.05
frames = np.asarray([pos[G] + (k - 2) * dirv + rng.normal(scale=0.01, size=(16, 3)) for k in range(5)])
np.save(os.path.join(OUT, "ref.npy"), ref)
np.save(os.path.join(OUT, "frames.npy"), frames)


def o(name, typ, **p):
    return {"name": name, "type": typ, "params": p}


T, D, A3 = {"indices": [0, 1, 2, 3]}, {"indices": [2, 7]}, {"indices": [3, 4, 5]}
C = dict(atoms={"indices": list(range(0, 8))}, atoms_b={"indices": list(range(5, 20))}, r0=0.35, p=6)
M = dict(atoms={"indices": list(range(0, 6))}, atoms_b={"indices": list(range(10, 18))})
Y = dict(atoms={"indices": list(range(2, 16))})
GG = {"indices": G}
OPS = [
    o("t1", "cv_bias", kind="torsion", atoms=T, func="harmonic", k=3.0, at=0.4),
    o("t2", "cv_bias", kind="torsion", atoms={"indices": [3, 2, 1, 0]}, func="upper_wall", k=5.0, at=-2.0),
    o("d1", "cv_bias", kind="distance", atoms=D, func="harmonic", k=100.0, at=0.3),
    o("d2", "cv_bias", kind="distance", atoms={"indices": [7, 2]}, func="lower_wall", k=50.0, at=0.9),
    o("a1", "cv_bias", kind="angle", atoms=A3, func="harmonic", k=4.0, at=1.5),
    o("a2", "cv_bias", kind="angle", atoms={"indices": [5, 4, 3]}, func="upper_wall", k=4.0, at=0.5),
    o("r1", "cv_bias", kind="rmsd", atoms=GG, ref_file="ref.npy", func="harmonic", k=200.0, at=0.05),
    o("r2", "cv_bias", kind="rmsd", atoms=GG, ref_file="ref.npy", squared=1, func="upper_wall", k=900.0, at=0.0),
    o("r3", "cv_rmsd_bias", group=GG, ref_file="ref.npy", k=150.0, at=0.08),
    o("p1", "cv_bias", kind="path_s", atoms=GG, frames_file="frames.npy", func="harmonic", k=2.0, at=2.5, **{"lambda": 40.0}),
    o("p2", "cv_bias", kind="path_z", atoms=GG, frames_file="frames.npy", func="upper_wall", k=30.0, at=-0.3,
      **{"lambda": 40.0}),
    o("c1", "cv_bias", kind="coordination", func="harmonic", k=1.0, at=2.0, **C),
    o("c2", "cv_bias", kind="coordination", func="upper_wall", k=3.0, at=1.0, **C),
    o("m1", "cv_bias", kind="com_distance", func="harmonic", k=20.0, at=0.4, **M),
    o("m2", "cv_bias", kind="com_distance", func="lower_wall", k=20.0, at=1.4, **M),
    o("y1", "cv_bias", kind="gyration", func="harmonic", k=40.0, at=0.2, **Y),
    o("y2", "cv_bias", kind="gyration", func="upper_wall", k=40.0, at=0.1, **Y),
    o("tb", "cv_table_bias", table="T2", kind="torsion", atoms=T, lo=-np.pi, hi=np.pi, nx=13,
      kind2="distance", atoms2=D, lo2=0.0, hi2=1.5, ny=11, periodic=0),
]
c0 = rng.normal(size=n_coefficients((13, 11)))
np.save(os.path.join(OUT, "T2.npy"), c0)


def system():
    s = mm.System()
    for _ in range(N):
        s.addParticle(12.0)
    s.setDefaultPeriodicBoxVectors(mm.Vec3(L, 0, 0), mm.Vec3(0, L, 0), mm.Vec3(0, 0, L))
    return s


def inst(group, tag, **kw):
    return {"operators": copy.deepcopy(OPS), "base_dir": OUT, "module": MOD, "force_group": group,
            "plan_file": os.path.join(OUT, f"plan_{tag}.txt"), "tables": {"T2": "T2.npy"}, **kw}


IA = inst(1, "A")
IB = inst(2, "B", cse=True, memory="arena", plan_cache=True)
cp = os.path.join(OUT, "plan_B.txt.cache.json")
if os.path.exists(cp):
    os.remove(cp)
s = system()
ia = attach(s, MAN, IA)
ib = attach(s, MAN, IB)
import molinkforce  # noqa: E402
fa, fb = (molinkforce.MOLINKForce.cast(s.getForce(i[0])) for i in (ia, ib))
plan_b = open(IB["plan_file"]).read()
print("B plan launches:", [ln.split()[0] for ln in plan_b.splitlines() if ln.startswith("launches")],
      "cv_group op 23 in plan:", any(ln.startswith("23 ") for ln in plan_b.splitlines()))
ctx = mm.Context(s, mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
ctx.setPositions(pos * u.nanometer)
ctx.setVelocitiesToTemperature(300.0, 1)
fails = 0


def grp(g):
    st = ctx.getState(getEnergy=True, getForces=True, groups={g})
    return (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
            np.asarray(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)))


def compare(label):
    global fails
    commit_checks.run()
    (ea, Fa), (eb, Fb) = grp(1), grp(2)
    de, df = abs(ea - eb), float(np.abs(Fa - Fb).max())
    ok = de <= 1e-10 * max(abs(ea), 1.0) and df <= 1e-6 * max(float(np.abs(Fa).max()), 1.0)
    fails += 0 if ok else 1
    print(f"{label:>18}: E_A {ea:.12f} E_B {eb:.12f} |dE| {de:.3g}  max|dF| {df:.3g} (max|F| {np.abs(Fa).max():.3g})  "
          f"{'PASS' if ok else 'FAIL'}", flush=True)
    return {"label": label, "E_A": ea, "E_B": eb, "dE": de, "dF": df, "maxF": float(np.abs(Fa).max()), "pass": ok}


res = [compare("initial")]
c1 = c0 * 2.0 + 0.3
for f in (fa, fb):
    f.setTableValues(0, list(c1))
    f.updateParametersInContext(ctx)
res.append(compare("after table swap"))
ctx.getIntegrator().step(200)
res.append(compare("after 200 steps"))
del ctx
# 计划缓存:同样的实例再 attach 一次应命中缓存(命中时缓存文件不重写:mtime 不变;日志里有"读缓存")
mt0 = os.stat(cp).st_mtime_ns
attach(system(), MAN, inst(2, "B", cse=True, memory="arena", plan_cache=True))
hit = os.stat(cp).st_mtime_ns == mt0
print("plan cache hit on second attach:", hit)
fails += 0 if hit else 1

# 计时:各自一个 Context
ctxs = {}
for tag, I in (("A", inst(0, "A")), ("B", inst(0, "B", cse=True, memory="arena"))):
    s2 = system()
    attach(s2, MAN, I)
    c = mm.Context(s2, mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    c.setPositions(pos * u.nanometer)
    c.setVelocitiesToTemperature(300.0, 1)
    c.getIntegrator().step(200)
    c.getState(getEnergy=True)
    ctxs[tag] = c
ms = {k: [] for k in ctxs}
for _ in range(5):
    for k, c in ctxs.items():
        t0 = time.perf_counter()
        c.getIntegrator().step(STEPS)
        c.getState(getEnergy=True)
        ms[k].append(1e3 * (time.perf_counter() - t0) / STEPS)
for k, v in ms.items():
    print(f"{k} ms/step: " + " ".join(f"{x:.4f}" for x in v) + f"  median {np.median(v):.4f}")
json.dump({"checks": res, "cache_hit": hit, "ms_per_step": ms, "steps": STEPS}, open(os.path.join(OUT, "e2e.json"), "w"),
          indent=1)
print("ALL PASS" if fails == 0 else f"{fails} FAIL")
sys.exit(1 if fails else 0)
