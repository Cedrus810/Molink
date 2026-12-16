"""P3.1 / P3.2 冒烟：模块间共享 GPU buffer 与模块依赖图（docs/MODULE_DATAFLOW_DESIGN.md §5；2026-12-16）。

被测模块 dataflow_probe（sdk/examples/dataflow_probe）：
  geom（只产出共享缓冲 g_i = (r_i, u_i)，不给力）→ harm（读 g，U = Σ ½ k r²）；harm_direct 在模块内用同一设备函数现算 g。
三个 Force，各在自己的 force group：
  A  一个 MOLINKForce 挂 [harm k1 (0), harm k2 (1), geom (2)]：消费者下标在前、生产者在后，依赖图要把 geom 排到最前
  B  一个 MOLINKForce 挂 [harm_direct k1, harm_direct k2]：没有共享缓冲（参照：同一算法、同一舍入）
  C  CustomExternalForce ½ (k1 + k2)(x² + y² + z²)（double，物理参照）
判据：
  D1 合法性：缺生产者、两个生产者、环、重名、标准名、同模块既读又写、非 abi.module、未声明的缓冲名都报错（不用 GPU）
  D2 顺序：A 的 getModuleOrder = [2, 0, 1]；不声明共享缓冲时 = 下标顺序
  D3 A 与 B 力、能量逐位相同（初态、换一组坐标后、再换回初态：生产者若排在消费者后面，消费者读到上一次的 g，换坐标后就不同）；
     A 与 C 的力相对误差 ≤ 1e-5（float32 坐标 / 中间量 / 力，单精度 eps 1.2e-7，每个分量约 10 次运算）；
     同一输入重复算逐位相同。平台：CUDA single / mixed / double；Reference（宿主中转）
  D5 XML：A 存成版本 3、读回再存逐字相同、读回后顺序与数值不变；B 仍是版本 2
另：geom 没设 setModuleProducesForces(false) 时，模块在 create 时报错，报错原文带模块的说明。
用法：check.py <libmolink_dataflow_probe_cuda.so> <outdir>
"""
import json
import os
import sys

import numpy as np
import openmm as mm

mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
import molinkforce  # noqa: E402

LIB, OUT = sys.argv[1], sys.argv[2]
N, K1, K2 = 64, 50.0, 30.0
rng = np.random.default_rng(5)
X0 = rng.uniform(-1.5, 1.5, (N, 3))
X1 = rng.uniform(-1.5, 1.5, (N, 3))
fails = 0
results = {}


def check(ok, what):
    global fails
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}", flush=True)
    fails += 0 if ok else 1


def cfg(role, k=None):
    d = {"role": role, "buffer": "geom_r"}
    if k is not None:
        d["k"] = k
    # 末尾加空格: OpenMM 8.5.2 的 XML 读取在属性值以 &quot;} 结尾时出错(丢掉 "}"; OpenMM 自己的 Force 名字也一样,
    # 读回乱码), 与 MOLINKForce 无关, 旧构建 b6 同样复现(RESULTS.md §3)
    return json.dumps(d) + " "


def force_A(geom_flag=True):
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(LIB)
    f.setModuleConfig(cfg("harm", K1))
    m1 = f.addModule(LIB, cfg("harm", K2))
    m2 = f.addModule(LIB, cfg("geom"))
    f.addSharedBuffer("geom_r", "float32", 4 * N)
    f.addModuleOutput("geom_r", m2)
    f.addModuleInput("geom_r", 0)
    f.addModuleInput("geom_r", m1)
    if geom_flag:
        f.setModuleProducesForces(m2, False)
    return f


def force_B():
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(LIB)
    f.setModuleConfig(json.dumps({"role": "harm_direct", "k": K1}))
    f.addModule(LIB, json.dumps({"role": "harm_direct", "k": K2}))
    return f


def system(with_c=True, **kw):
    s = mm.System()
    for _ in range(N):
        s.addParticle(1.0)
    a, b = force_A(**kw), force_B()
    a.setForceGroup(1)
    b.setForceGroup(2)
    s.addForce(a)
    s.addForce(b)
    if with_c:
        c = mm.CustomExternalForce("0.5*kk*(x^2+y^2+z^2)")
        c.addGlobalParameter("kk", K1 + K2)
        for i in range(N):
            c.addParticle(i, [])
        c.setForceGroup(3)
        s.addForce(c)
    return s


def evaluate(ctx, group):
    st = ctx.getState(getForces=True, getEnergy=True, groups={group})
    return (np.asarray(st.getForces(asNumpy=True)._value), st.getPotentialEnergy()._value)


# ---------------------------------------------------------------- D1 / D2(不用 GPU)
print("D1 / D2: declarations, graph checks and order")


def raises(fn, needle, what):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        ok = needle in str(e)
        check(ok, f"{what}: {str(e).splitlines()[0][:150]}")
        return
    check(False, f"{what}: no error")


check(force_A().getModuleOrder() == [2, 0, 1], f"order of A (consumers 0, 1; producer 2) = {force_A().getModuleOrder()}")
check(force_B().getModuleOrder() == [0, 1], "no shared buffers: order = module index order")


def missing():
    f = force_B()
    f.addSharedBuffer("x", "float32", 4)
    f.addModuleInput("x", 1)
    f.getModuleOrder()


def two_producers():
    f = force_B()
    f.addSharedBuffer("x", "float32", 4)
    f.addModuleOutput("x", 0)
    f.addModuleOutput("x", 1)
    f.getModuleOrder()


def cycle():
    f = force_B()
    f.addSharedBuffer("x", "float32", 4)
    f.addSharedBuffer("y", "float32", 4)
    f.addModuleOutput("x", 0)
    f.addModuleInput("x", 1)
    f.addModuleOutput("y", 1)
    f.addModuleInput("y", 0)
    f.getModuleOrder()


def dup():
    f = force_B()
    f.addSharedBuffer("x", "float32", 4)
    f.addSharedBuffer("x", "float32", 4)


def std_name():
    force_B().addSharedBuffer("positions", "float32", 4)


def read_write():
    f = force_B()
    f.addSharedBuffer("x", "float32", 4)
    f.addModuleOutput("x", 0)
    f.addModuleInput("x", 0)


def not_abi():
    molinkforce.MOLINKForce("kokkos.restraint").addSharedBuffer("x", "float32", 4)


def undeclared():
    force_B().addModuleInput("nope", 0)


def bad_dtype():
    force_B().addSharedBuffer("x", "float16", 4)


raises(missing, "which no module writes", "consumer without producer")
raises(two_producers, "two producers", "two producers")
raises(cycle, "cycle", "cycle")
raises(dup, "declared twice", "duplicate name")
raises(std_name, "standard buffer", "standard buffer name")
raises(read_write, "already writes", "same module reads and writes")
raises(not_abi, "only for 'abi.module'", "backend other than abi.module")
raises(undeclared, "not a declared shared buffer", "undeclared buffer name")
raises(bad_dtype, "not one of", "unsupported dtype")

# ---------------------------------------------------------------- D3
print("D3: A (shared buffer) vs B (in-module) vs C (CustomExternalForce)")
platforms = [("CUDA", {"Precision": p}) for p in ("single", "mixed", "double")] + [("Reference", {})]
for name, props in platforms:
    label = name + (f"/{props['Precision']}" if props else "")
    ctx = mm.Context(system(), mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(name), props)
    rec = {}
    for tag, X in (("x0", X0), ("x1", X1), ("x0 again", X0)):
        ctx.setPositions(X)
        fa, ea = evaluate(ctx, 1)
        fb, eb = evaluate(ctx, 2)
        fc, ec = evaluate(ctx, 3)
        fa2, ea2 = evaluate(ctx, 1)
        rel = float(np.max(np.abs(fa - fc)) / np.max(np.abs(fc)))
        rec[tag] = {"A_vs_B_force_bitwise": bool(np.array_equal(fa, fb)), "A_vs_B_energy": [ea, eb],
                    "A_vs_C_force_rel": rel, "A_vs_C_energy_rel": abs(ea - ec) / abs(ec)}
        check(np.array_equal(fa, fb) and ea == eb, f"{label} {tag}: A == B bitwise (forces, energy {ea!r})")
        check(rel <= 1e-5, f"{label} {tag}: A vs C max |dF| / max |F| = {rel:.2e}; energy rel {abs(ea - ec) / abs(ec):.2e}")
        check(np.array_equal(fa, fa2) and ea == ea2, f"{label} {tag}: repeat bitwise")
    results[label] = rec
    del ctx

print("module create error when geom still produces forces")
try:
    mm.Context(system(geom_flag=False), mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"))
    check(False, "no error")
except Exception as e:  # noqa: BLE001
    check("produces_forces false" in str(e), str(e).splitlines()[0][:200])

# ---------------------------------------------------------------- D6(P3.3)
print("D6: setConcurrentModules(true) (one stream per module, events from the graph) vs the single stream")
if hasattr(molinkforce.MOLINKForce, "setConcurrentModules"):
    for prec in ("single", "mixed", "double"):
        s = mm.System()
        for _ in range(N):
            s.addParticle(1.0)
        for g, conc in ((1, False), (2, True)):
            for make in (force_A, force_B):
                f = make()
                f.setConcurrentModules(conc)
                f.setForceGroup(g if make is force_A else g + 2)
                s.addForce(f)
        ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": prec})
        for tag, X in (("x0", X0), ("x1", X1), ("x0 again", X0)):
            ctx.setPositions(X)
            fa, ea = evaluate(ctx, 1)
            fac, eac = evaluate(ctx, 2)
            fb, eb = evaluate(ctx, 3)
            fbc, ebc = evaluate(ctx, 4)
            check(np.array_equal(fa, fac) and ea == eac and np.array_equal(fb, fbc) and eb == ebc and
                  np.array_equal(fac, fbc), f"CUDA/{prec} {tag}: concurrent == single stream bitwise (A and B)")
        ctx.getIntegrator().step(200)   # 动力学里也一样:A 串行 / A 并发 / B 串行 / B 并发 四份力都在同一 System 里
        fa, ea = evaluate(ctx, 1)
        fac, eac = evaluate(ctx, 2)
        check(np.array_equal(fa, fac) and ea == eac, f"CUDA/{prec} after 200 steps: concurrent == single stream bitwise")
        del ctx
    x = mm.XmlSerializer.serialize(s)
    check('concurrentModules="1"' in x and mm.XmlSerializer.serialize(mm.XmlSerializer.deserialize(x)) == x,
          "XML keeps concurrentModules")
else:
    check(False, "this build has no setConcurrentModules")

# ---------------------------------------------------------------- D5
print("D5: XML")
s = system(with_c=False)
x1 = mm.XmlSerializer.serialize(s)
s2 = mm.XmlSerializer.deserialize(x1)
x2 = mm.XmlSerializer.serialize(s2)
check(x1 == x2, "serialize -> deserialize -> serialize identical")
if x1 != x2:
    import difflib
    print("\n".join(list(difflib.unified_diff(x1.splitlines(), x2.splitlines(), lineterm="", n=0))[:12]))
check('version="3"' in x1.split("<Force")[1].split(">")[0] or 'version="3"' in x1, "A written as version 3")
fa2 = molinkforce.MOLINKForce.cast(s2.getForce(0))
check(fa2.getModuleOrder() == [2, 0, 1] and not fa2.getModuleProducesForces(2) and fa2.getModuleInputs(1) == ["geom_r"],
      "read back: order, produces_forces, inputs")
sb = mm.System()
for _ in range(N):
    sb.addParticle(1.0)
sb.addForce(force_B())
xb = mm.XmlSerializer.serialize(sb)
check('version="2"' in xb and "SharedBuffers" not in xb, "B (no shared buffers) still version 2")
ctx = mm.Context(s2, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"))
ctx.setPositions(X1)
fa, ea = evaluate(ctx, 1)
fb, eb = evaluate(ctx, 2)
check(np.array_equal(fa, fb) and ea == eb, "deserialized system: A == B bitwise")
with open(os.path.join(OUT, "system_A_B.xml"), "w") as fh:
    fh.write(x1)
with open(os.path.join(OUT, "check.json"), "w") as fh:
    json.dump(results, fh, indent=1)
print(f"{'ALL PASS' if fails == 0 else f'{fails} FAIL'}")
sys.exit(1 if fails else 0)
