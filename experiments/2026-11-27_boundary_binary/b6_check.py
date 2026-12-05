"""B6（openmm-ES docs/design_opes_gpu_table.md）冒烟：MOLINKForce 表只上传改过的那段 + setTableValuesRange。

被测模块 abi_probe（表 "w"，U = s·Σ 0.5 k_i w[g_i] |D_i|²）。每一项都和"用同一张最终表新建的 Context"比，
能量和力要逐位相同（同一模块、同一输入；新建的 Context 是整体上传，作参照）：
  1. setTableValuesRange 改中间一段 → update → 对照
  2. setTableValues 整表、只改远处一个元素 → 对照
  3. 什么都不改再 update → 对照（不上传）
  4. 两个 Context 共用同一个 Force：只更新 A，B 仍是旧表；再更新 B → 各自对照
  5. M-B 两个模块各一张表，只改模块 1 的表 → 对照
  6. 开异步执行（setAsyncExecution）的 Context，做 1 → 对照
  7. 越界报错：offset + len > 表长、offset < 0
计时（仅新构建有 setTableValuesRange）：表长 L = 327,683（≈ 2.6 MB），只改前 N = 58,048 个 double（≈ 0.46 MB）时
updateParametersInContext 的耗时；旧构建同样的表整表 setTableValues + update 作对照（--timing-only 跑旧构建）。
用法：b6_check.py <abi_probe.so> [--timing-only]
"""
import os
import sys
import time

import numpy as np
import openmm as mm

mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
import molinkforce  # noqa: E402

LIB = sys.argv[1]
TIMING_ONLY = "--timing-only" in sys.argv
N, L = 64, 97
cuda = mm.Platform.getPlatformByName("CUDA")
rng = np.random.default_rng(11)
X = rng.uniform(0.2, 2.8, (N, 3))
K = rng.uniform(10.0, 100.0, N)
fails = 0


def check(ok, what):
    global fails
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}", flush=True)
    fails += 0 if ok else 1


def probe(f, table_len, module=None, g_shift=0):
    """Add per-particle params (k, x0, y0, z0, g) and table w to module (None: module 0 already in f)."""
    m = 0 if module is None else module
    for name in ("k", "x0", "y0", "z0", "g"):
        f.addPerParticleParameter(name, m)
    for i in range(N):
        f.addParticle([K[i], X[i, 0] + 0.1, X[i, 1] - 0.1, X[i, 2] + 0.05, float((i * 7 + g_shift) % table_len)], m)
    t = f.addTable("w", [table_len], m)
    f.addGlobalParameter("s" if m == 0 else f"s{m}", 1.0, m)
    return t


def system(w0, w1=None, table_len=L, asyn=False):
    s = mm.System()
    for _ in range(N):
        s.addParticle(1.0)
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(LIB)
    f.setModuleConfig("{}")
    probe(f, table_len)
    f.setTableValues(0, list(w0))
    if w1 is not None:
        m1 = f.addModule(LIB, "{}")
        probe(f, table_len, m1, g_shift=3)
        f.setTableValues(0, list(w1), m1)
    if asyn:
        f.setAsyncExecution(True)
    f.setForceGroup(1)
    s.addForce(f)
    return s, f


def ctx(s):
    c = mm.Context(s, mm.VerletIntegrator(0.001), cuda, {"Precision": "mixed", "DeterministicForces": "true"})
    c.setPositions(X)
    return c


def ef(c):
    st = c.getState(getEnergy=True, getForces=True, groups={1})
    return st.getPotentialEnergy()._value, np.asarray(st.getForces(asNumpy=True)._value)


def same(a, b):
    return a[0] == b[0] and np.array_equal(a[1].view(np.uint64), b[1].view(np.uint64))


def ref(w0, w1=None, table_len=L):
    s, _ = system(w0, w1, table_len)
    c = ctx(s)
    out = ef(c)
    del c
    return out


def timing():
    LT, NU = 327683, 58048
    w = rng.uniform(0.5, 1.5, LT)
    s, f = system(w, table_len=LT)
    c = ctx(s)
    ef(c)
    ranged = hasattr(f, "setTableValuesRange")
    t_set, t_upd = [], []
    for k in range(20):
        head = w[:NU] * (1.0 + 1e-6 * (k + 1))
        t0 = time.perf_counter()
        if ranged:
            f.setTableValuesRange(0, 0, head)
        else:
            w2 = w.copy()
            w2[:NU] = head
            f.setTableValues(0, w2)
        t1 = time.perf_counter()
        f.updateParametersInContext(c)
        ef(c)
        t2 = time.perf_counter()
        t_set.append((t1 - t0) * 1e3)
        t_upd.append((t2 - t1) * 1e3)
    print(f"[timing] table {LT} doubles, first {NU} changed, {'setTableValuesRange' if ranged else 'setTableValues (whole)'}: "
          f"set {np.median(t_set):.3f} ms, update + one evaluation {np.median(t_upd):.3f} ms (median of 20)", flush=True)
    s0, _ = system(w, table_len=LT)
    c0 = ctx(s0)
    t_eval = []
    for _ in range(20):
        t0 = time.perf_counter()
        ef(c0)
        t_eval.append((time.perf_counter() - t0) * 1e3)
    print(f"[timing] one evaluation alone {np.median(t_eval):.3f} ms (median of 20)", flush=True)


if TIMING_ONLY:
    timing()
    sys.exit(0)

w0 = rng.uniform(0.5, 1.5, L)
print("[1] setTableValuesRange in the middle", flush=True)
s, f = system(w0)
c = ctx(s)
check(same(ef(c), ref(w0)), "initial == fresh Context")
w = w0.copy()
w[40:47] = rng.uniform(0.5, 1.5, 7)
f.setTableValuesRange(0, 40, w[40:47])
check(not same(ef(c), ref(w)), "before update the Context still has the old table")
f.updateParametersInContext(c)
check(same(ef(c), ref(w)), "after update == fresh Context with the new table")
print("[2] whole setTableValues, one far element changed", flush=True)
w[L - 2] += 0.25
f.setTableValues(0, w)
f.updateParametersInContext(c)
check(same(ef(c), ref(w)), "== fresh Context")
w[0] = -0.0 if w[0] == 0.0 else w[0] * 2.0
f.setTableValues(0, w)
f.updateParametersInContext(c)
check(same(ef(c), ref(w)), "first element changed == fresh Context")
print("[3] update with nothing changed", flush=True)
f.updateParametersInContext(c)
check(same(ef(c), ref(w)), "== fresh Context")
print("[4] two Contexts share the Force", flush=True)
cb = ctx(s)
check(same(ef(cb), ref(w)), "B starts with the current table")
w_old = w.copy()
w[10:20] = rng.uniform(0.5, 1.5, 10)
f.setTableValuesRange(0, 10, w[10:20])
f.updateParametersInContext(c)
check(same(ef(c), ref(w)) and same(ef(cb), ref(w_old)), "A updated, B still old")
f.updateParametersInContext(cb)
check(same(ef(cb), ref(w)), "B updated")
del c, cb
print("[5] M-B: two modules, only module 1's table changed", flush=True)
v0 = rng.uniform(0.5, 1.5, L)
s, f = system(w0, v0)
c = ctx(s)
check(same(ef(c), ref(w0, v0)), "initial == fresh Context")
v = v0.copy()
v[50:60] = rng.uniform(0.5, 1.5, 10)
f.setTableValuesRange(0, 50, v[50:60], 1)
f.updateParametersInContext(c)
check(same(ef(c), ref(w0, v)), "module 1 changed == fresh Context")
w = w0.copy()
w[90] = 3.0
f.setTableValuesRange(0, 90, [3.0], 0)
v[0] = 0.75
f.setTableValuesRange(0, 0, [0.75], 1)
f.updateParametersInContext(c)
check(same(ef(c), ref(w, v)), "both modules changed == fresh Context")
del c
print("[6] async execution", flush=True)
s, f = system(w0, asyn=True)
c = ctx(s)
check(same(ef(c), ref(w0)), "initial == fresh Context (sync)")
w = w0.copy()
w[30:35] = rng.uniform(0.5, 1.5, 5)
f.setTableValuesRange(0, 30, w[30:35])
f.updateParametersInContext(c)
check(same(ef(c), ref(w)), "after update == fresh Context (sync)")
c.getIntegrator().step(5)
del c
print("[7] range errors", flush=True)
for args, what in (((0, L - 2, [1.0, 2.0, 3.0]), "offset + len > table length"), ((0, -1, [1.0]), "offset < 0"),
                   ((0, L + 1, []), "offset > table length")):
    try:
        f.setTableValuesRange(*args)
        check(False, what + " rejected")
    except Exception as e:  # noqa: BLE001
        check("cannot write" in str(e), f"{what} rejected: {str(e)[:80]}")
f.setTableValuesRange(0, L, [])  # empty write at the end: allowed, nothing changes
check(True, "empty write at the end allowed")
timing()
print(f"failures: {fails}", flush=True)
sys.exit(1 if fails else 0)
