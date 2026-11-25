"""任务 3 第 3 步(180 GPU):DPA4 边压实。
1. 正确性:cubic / md 两个构型,压实版(new_cubic_c2,C2 = 15837)与不压实版(new_cubic,C = 46665)各建 3 个 Context(mixed);
   判据 |E_c − E_n| ≤ 2·max(N_c, N_n),力同(N = 各自 3 次的两两最大差;DPA4 的 JAX 路运行间不逐位相同,任务 1 §1)。
2. 溢出负对照:new_cubic_c2bad(C2 = 截断内对数 − 10)连续评估,期望第 1–3 次之内报错,信息含 --pair-capacity。
3. 计时:Verlet 0.5 fs,预热 20 步,计 100 步 × 3 轮,ms/步 中位数;压实版与不压实版同卡同脚本。
用法:compact_check.py <exp_dir> <jax_mlp.so>
"""
import json
import os
import sys
import time

import numpy as np
import openmm as mm
import openmm.unit as u

mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
import molinkforce  # noqa: E402

HERE, LIB = sys.argv[1], sys.argv[2]
PLUGIN = os.environ["MOLINK_PJRT_PLUGIN"]
PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
KJ, KJNM = u.kilojoule_per_mole, u.kilojoule_per_mole / u.nanometer
cuda = mm.Platform.getPlatformByName("CUDA")
c = np.load(os.path.join(PHASEA, "cfg.npz"))
o = np.load(os.path.join(PHASEA, "omm.npz"))
sym = [str(x) for x in c["cubic/sym"]]
box = c["cubic/box"]
fails = 0


def check(ok, what):
    global fails
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}", flush=True)
    fails += 0 if ok else 1


def system(mdir):
    meta = json.load(open(os.path.join(mdir, "meta.json")))
    s = mm.System()
    for x in sym:
        s.addParticle({"H": 1.008, "O": 15.999}[x])
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(0.6)
    for _ in sym:
        nb.addParticle(0.0, 0.1, 0.0)
    s.addForce(nb)
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(LIB)
    f.setModuleConfig(json.dumps({"plugin": PLUGIN, "executable": os.path.join(mdir, "model.pjrt"),
                                  "meta": os.path.join(mdir, "meta.json")}))
    f.addNeighborList("dpa4", list(range(len(sym))), [], meta["rcut_nm"])
    f.setForceGroup(1)
    s.addForce(f)
    return s


def single(mdir, pos):
    out = []
    for _ in range(3):
        ctx = mm.Context(system(mdir), mm.VerletIntegrator(0.0005), cuda, {"Precision": "mixed"})
        ctx.setPositions(pos)
        st = ctx.getState(getEnergy=True, getForces=True, groups={1})
        out.append((st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM))))
        del ctx
    ne = max(abs(out[a][0] - out[b][0]) for a in range(3) for b in range(a + 1, 3))
    nf = max(float(np.abs(out[a][1] - out[b][1]).max()) for a in range(3) for b in range(a + 1, 3))
    return out, ne, nf


print("[correctness] compact (C2 15837) vs no compaction (C 46665), mixed, group 1", flush=True)
for tag, pos in (("cubic", c["cubic/pos"]), ("md", o["md/pos"])):
    rc, nec, nfc = single(os.path.join(HERE, "new_cubic_c2"), pos)
    rn, nen, nfn = single(os.path.join(HERE, "new_cubic"), pos)
    de = max(abs(a[0] - b[0]) for a in rc for b in rn)
    df = max(float(np.abs(a[1] - b[1]).max()) for a in rc for b in rn)
    print(f"  {tag}: E compact {rc[0][0]:.6f} full {rn[0][0]:.6f}; max |dE| {de:.3g} (noise {nec:.3g} / {nen:.3g}), "
          f"max |dF| {df:.3g} (noise {nfc:.3g} / {nfn:.3g}); max|F| {np.abs(rn[0][1]).max():.4g}", flush=True)
    check(de <= 2 * max(nec, nen) and df <= 2 * max(nfc, nfn), f"{tag}: compact within 2x run-to-run noise of no compaction")

print("[overflow] C2 = pairs within cutoff - 10 -> error", flush=True)
ctx = mm.Context(system(os.path.join(HERE, "new_cubic_c2bad")), mm.VerletIntegrator(0.0005), cuda, {"Precision": "mixed"})
ctx.setPositions(c["cubic/pos"])
err = None
for k in range(1, 6):
    try:
        ctx.getState(getEnergy=True, getForces=True, groups={1})
    except Exception as e:  # noqa: BLE001
        err = (k, str(e))
        break
del ctx
if err:
    print(f"  error at evaluation {err[0]}: {err[1][:300]}", flush=True)
check(err is not None and err[0] <= 3 and "--pair-capacity" in err[1], "overflow stops within 3 evaluations, message names --pair-capacity")

print("[timing] Verlet 0.5 fs, warm-up 20 steps, 100 steps x 3 rounds", flush=True)
res = {}
for name, d in (("full", "new_cubic"), ("compact", "new_cubic_c2")):
    integ = mm.VerletIntegrator(0.0005)
    ctx = mm.Context(system(os.path.join(HERE, d)), integ, cuda, {"Precision": "mixed"})
    ctx.setPositions(c["cubic/pos"])
    integ.step(20)
    ctx.getState(getEnergy=True)
    per = []
    for _ in range(3):
        t = time.perf_counter()
        integ.step(100)
        ctx.getState(getEnergy=True)
        per.append((time.perf_counter() - t) / 100 * 1e3)
    res[name] = float(np.median(per))
    print(f"  {name}: " + ", ".join(f"{x:.2f}" for x in per) + f" ms/step (median {res[name]:.2f})", flush=True)
    del ctx, integ
print(f"  compact / full = {res['compact'] / res['full']:.3f}", flush=True)
print(f"failures: {fails}", flush=True)
sys.exit(1 if fails else 0)
