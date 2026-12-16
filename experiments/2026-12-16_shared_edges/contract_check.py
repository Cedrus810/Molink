"""共享缓冲语义契约与完整 module_graph 入口(P3.6–P3.10;docs/MODULE_DATAFLOW_DESIGN.md §9;2026-12-16 复核后)。

全部经正式入口 molink.forces.attach(module_graph)建 Force(另有两项直接用 MOLINKForce,验证绕开 Python 也拦得住)。
体系同 check.py(pair_mlp,cubic 水 306 原子,周期;NonbondedForce 参数全 0,只为建邻居表)。
  P1  契约一致:edge_builder(rcut 0.5)+ 两个 shared_edges 模型,concurrent_modules = true;
      对 X(按边压实,各自挑边)力相对差 ≤ 2·max(X 对 CPU 参照, X2 对 X)(同 check.py 的依据);
      getConcurrentModules() 为 True;两个 jax 模块都自动带上 tag,溢出检查按 tag 登记,commit_checks.scopes_of 含这两个 tag
  N1  cutoff 不一致(复核的反例):edge_builder rcut 0.4(邻居表 d_max 0.5)+ rcut 0.5 的模型 → 建 Context 时报错,
      点名 rcut_nm 0.5 / 0.4;直接用 MOLINKForce(不经 Python 入口)同样报错
  N2  原子集合不一致:edge_builder 的邻居表只含前 300 个原子 → atoms "group" ≠ 模型要求的 "all" → 报错
  N3  错误连接:edge_builder E = 9000,模型 E = 5000(边表长度不同)→ 模型 create 报错(按 count 认不出边表)
  N4  生产者不声明契约:旧 dataflow_probe(df-20261216T142058,没有 molink_module_buffer_contract)作生产者,
      新 dataflow_probe 作消费者 → 报 "declares no contract";另 geom / harm 的 origin 标签不一致 → 报错;
      Reference 平台(宿主中转)同样报错
  E1  溢出经提交前检查拦下:edge_builder E = 5000 + y_small,走一步后 commit_checks.run(scopes) 报错(不用等下一次力评估)
  X1  XML(P3.9):P1 的 System 存 → 读 → 存逐字相同(版本 3、concurrentModules);读回的 System 建 Context,力与原 Context
      同一判据下一致
用法:contract_check.py <jax_mlp.so> <edge_builder.so> <exp dir> <new dataflow_probe.so> <old dataflow_probe.so>
"""
import json
import os
import sys

import numpy as np
import openmm as mm
import openmm.unit as u
import yaml

from molink.forces import attach
from molink.runtime import commit_checks

JAX_LIB, EB_LIB, HERE, DF_NEW, DF_OLD = sys.argv[1:6]
PLUGIN = os.environ["MOLINK_PJRT_PLUGIN"]
MANIFEST = yaml.safe_load(open("/home/ruigengji/molink/molink/forces/manifests/module_graph.yaml"))
c = np.load("/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
SYM, BOX = [str(x) for x in c["cubic/sym"]], c["cubic/box"]
N = len(SYM)
POS = np.load("/home/ruigengji/molink/experiments/2026-11-19_dpa4_openmm/inputs/cubic_pos.npy")
REF = np.load(os.path.join(HERE, "x_compact", "cpu_ref_cubic.npz"))
KJ, KJNM = u.kilojoule_per_mole, u.kilojoule_per_mole / u.nanometer
cuda = mm.Platform.getPlatformByName("CUDA")
fails = 0


def check(ok, what):
    global fails
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}", flush=True)
    fails += 0 if ok else 1


def jcfg(d):
    return {"plugin": PLUGIN, "executable": os.path.join(HERE, d, "model.pjrt"), "meta": os.path.join(HERE, d, "meta.json")}


def graph(rcut=0.5, cap=9000, model="y_shared", consumers=2, group_a="all", concurrent=True):
    mods = [{"library": EB_LIB, "config": {"rcut_nm": rcut, "capacity": cap, "edges": "edges", "count": "ecount"},
             "outputs": ["edges", "ecount"], "produces_forces": False,
             "neighbor_lists": [{"name": "nl", "group_a": group_a, "d_max": 0.5}]}]
    mods += [{"library": JAX_LIB, "config": jcfg(model), "inputs": ["edges", "ecount"]} for _ in range(consumers)]
    return {"force_group": 2, "concurrent_modules": concurrent, "modules": mods,
            "shared_buffers": [{"name": "edges", "dtype": "int32", "count": 2 * cap},
                               {"name": "ecount", "dtype": "int32", "count": 2}]}


def x_instance(group):
    return {"force_group": group, "modules": [{"library": JAX_LIB, "config": jcfg("x_compact"),
                                               "neighbor_lists": [{"name": "nl", "group_a": "all", "d_max": 0.5}]}]}


def system():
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
    return s


def grp(ctx, g):
    st = ctx.getState(getEnergy=True, getForces=True, groups={g})
    return st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM))


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def refused(make_system, needle, what, platform=cuda, props=None):
    try:
        s = make_system()
        mm.Context(s, mm.VerletIntegrator(0.0005), platform, props if props is not None else {"Precision": "mixed"})
        check(False, f"{what}: accepted")
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        check(needle in msg, f"{what}: {' / '.join(x.strip() for x in msg.splitlines()[:3])[:300]}")


# ---------------------------------------------------------------- P1
print("P1: matching contracts, two shared_edges models, concurrent_modules, commit checks (module_graph entry)")
s = system()
ix = attach(s, MANIFEST, x_instance(1))
iy = attach(s, MANIFEST, graph())
attach(s, MANIFEST, x_instance(4))
import molinkforce  # noqa: E402
fy = molinkforce.MOLINKForce.cast(s.getForce(iy[0]))
check(fy.getConcurrentModules(), f"getConcurrentModules() = {fy.getConcurrentModules()} (instance concurrent_modules: true)")
tags = [json.loads(fy.getModuleConfig(k)).get("tag") for k in range(fy.getNumModules())]
check(tags[0] is None and all(t and t.startswith("mg-") for t in tags[1:]), f"module tags {tags}")
keys = {k for k in commit_checks.registered() if k and k[0] == "jax_mlp_overflow"}
check(all(any(t in k for k in keys) for t in tags[1:]), f"overflow checks registered by tag: {len(keys)} jax key(s)")
ctx = mm.Context(s, mm.VerletIntegrator(0.0005), cuda, {"Precision": "mixed"})
scopes = commit_checks.scopes_of(ctx)
check(set(tags[1:]) <= set(scopes or ()), f"scopes_of(context) contains the graph's tags ({len(scopes or ())} tag(s))")
ctx.setPositions(POS)
(ex, fx), (ey, fy2), (ex2, fx2) = grp(ctx, 1), grp(ctx, 2), grp(ctx, 4)
lim = 2 * max(rel(fx, REF["F"]), rel(fx2, fx))
check(rel(fy2, 2 * fx) <= lim, f"two shared models vs 2·X: force {rel(fy2, 2 * fx):.2e} (limit {lim:.2e}), energy {ey:.6f} vs {2 * ex:.6f}")
commit_checks.run(scopes)
check(True, "commit checks pass on a good step")

# ---------------------------------------------------------------- X1 (P3.9)
print("X1: XML round trip of the graph and a Context from the read-back System")
x1 = mm.XmlSerializer.serialize(s)
s2 = mm.XmlSerializer.deserialize(x1)
check(mm.XmlSerializer.serialize(s2) == x1, "serialize -> deserialize -> serialize identical")
f2 = molinkforce.MOLINKForce.cast(s2.getForce(iy[0]))
f1 = molinkforce.MOLINKForce.cast(s.getForce(iy[0]))
same_cfg = all(f2.getModuleConfig(k) == f1.getModuleConfig(k) for k in range(f1.getNumModules()))
check(same_cfg, "module configs identical after the round trip (they end in '\"}', which OpenMM's XML reader truncates)")
check('concurrentModules="1"' in x1 and 'version="3"' in x1, "XML has version 3 and concurrentModules")
ctx2 = mm.Context(s2, mm.VerletIntegrator(0.0005), cuda, {"Precision": "mixed"})
ctx2.setPositions(POS)
ey3, fy3 = grp(ctx2, 2)
check(rel(fy3, fy2) <= lim, f"read-back System: force vs original {rel(fy3, fy2):.2e} (limit {lim:.2e})")
del ctx, ctx2

# ---------------------------------------------------------------- N1–N4
print("N1: producer cutoff 0.4 nm, model cutoff 0.5 nm (the review's counterexample)")


def n1_entry():
    s = system()
    attach(s, MANIFEST, graph(rcut=0.4, consumers=1))
    return s


refused(n1_entry, "rcut_nm = 0.5", "module_graph entry")


def n1_direct():  # 绕开 Python 入口,直接建 MOLINKForce
    s = system()
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(EB_LIB)
    f.setModuleConfig(json.dumps({"rcut_nm": 0.4, "capacity": 9000, "edges": "edges", "count": "ecount"}))
    f.addNeighborList("nl", list(range(N)), [], 0.5)
    f.addSharedBuffer("edges", "int32", 18000)
    f.addSharedBuffer("ecount", "int32", 2)
    f.addModuleOutput("edges", 0)
    f.addModuleOutput("ecount", 0)
    f.setModuleProducesForces(0, False)
    m = f.addModule(JAX_LIB, json.dumps(jcfg("y_shared")))
    f.addModuleInput("edges", m)
    f.addModuleInput("ecount", m)
    s.addForce(f)
    return s


refused(n1_direct, "gives 0.4", "MOLINKForce directly")
print("N2: neighbor list of the producer covers 300 of 306 atoms")


def n2():
    s = system()
    attach(s, MANIFEST, graph(group_a=list(range(300)), consumers=1))
    return s


refused(n2, "atoms = all", "atom set")
print("N3: producer E = 9000, model E = 5000")


def n3():
    s = system()
    g = graph(consumers=1)
    g["modules"][1]["config"] = jcfg("y_small")
    attach(s, MANIFEST, g)
    return s


refused(n3, "exactly two shared int32 inputs", "edge list length")
print("N4: generic contracts (dataflow_probe)")


def probe_system(producer_lib, consumer_origin):
    s = mm.System()
    for _ in range(16):
        s.addParticle(1.0)
    inst = {"modules": [{"library": producer_lib, "config": {"role": "geom", "buffer": "g"}, "outputs": ["g"],
                         "produces_forces": False},
                        {"library": DF_NEW, "config": {"role": "harm", "buffer": "g", "k": 1.0, "origin": consumer_origin},
                         "inputs": ["g"]}],
            "shared_buffers": [{"name": "g", "dtype": "float32", "count": {"per_atom": 4}}]}
    attach(s, MANIFEST, inst)
    return s


refused(lambda: probe_system(DF_OLD, "0,0,0"), "declares no contract", "producer library without contracts")
refused(lambda: probe_system(DF_NEW, "1,0,0"), "origin = 1,0,0", "origin label differs (CUDA)")
refused(lambda: probe_system(DF_NEW, "1,0,0"), "origin = 1,0,0", "origin label differs (Reference, host staging)",
        platform=mm.Platform.getPlatformByName("Reference"), props={})
try:
    cx = mm.Context(probe_system(DF_NEW, "0,0,0"), mm.VerletIntegrator(0.001), cuda)
    cx.setPositions(np.random.default_rng(1).uniform(-1, 1, (16, 3)))
    cx.getState(getEnergy=True)
    check(True, "matching dataflow_probe contracts: Context runs")
except Exception as e:  # noqa: BLE001
    check(False, f"matching dataflow_probe contracts: {e}")

# ---------------------------------------------------------------- E1 (P3.8)
print("E1: edge overflow stopped by the commit check (E = 5000 < 7113 edges)")
s = system()
attach(s, MANIFEST, graph(cap=5000, model="y_small", consumers=1))
ctx = mm.Context(s, mm.VerletIntegrator(0.0005), cuda, {"Precision": "mixed"})
ctx.setPositions(POS)
ctx.getIntegrator().step(1)
try:
    commit_checks.run(commit_checks.scopes_of(ctx))
    check(False, "commit check passed despite the overflow")
except Exception as e:  # noqa: BLE001
    check("exceed" in str(e) or "overflow" in str(e), f"commit check: {str(e).splitlines()[0][:200]}")

print("ALL PASS" if fails == 0 else f"{fails} FAIL")
sys.exit(1 if fails else 0)
