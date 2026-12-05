"""任务 6（docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md）：fulda 5090 上 DPA4（306 原子水，立方盒）计时 + nsys。
用户 2026-11-25："任务 6 现在跑起来告诉对面"。

  bench.py check  <full_dir> <c2_dir>      正确性：两种导出在 cubic / md 两构型各 3 个 Context（mixed），
                                             压实对不压实 ≤ 2 × 运行间噪声（同任务 3）；另打印与 CPU float32 参照之差（看 5090 上有没有 TF32 那类大错）
  bench.py time   jax <model_dir> | deepmd <pt2>   计时：md 构型、300 K 初速 seed 2026、Verlet 0.5 fs、mixed，
                                             预热 20 步，100 步 × 3 轮，中位数（三项同一协议）
  bench.py nsys   jax <model_dir> | deepmd <pt2>   预热 20 步后 cuProfilerStart，NSTEPS 步，cuProfilerStop（配 nsys --capture-range=cudaProfilerApi）
jax 用 openmm_dev（180 副本）+ MOLINKForce 插件；deepmd 用 openmm_dpa4c + OpenMMML-DPA4C build/python。
"""
import ctypes
import json
import os
import sys
import time

import numpy as np
import openmm as mm
import openmm.unit as u

PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
KJ, KJNM = u.kilojoule_per_mole, u.kilojoule_per_mole / u.nanometer
c = np.load(os.path.join(PHASEA, "cfg.npz"))
o = np.load(os.path.join(PHASEA, "omm.npz"))
sym = [str(x) for x in c["cubic/sym"]]
box = c["cubic/box"]
NSTEPS = int(os.environ.get("NSTEPS", "50"))


def base_system():
    s = mm.System()
    for x in sym:
        s.addParticle({"H": 1.008, "O": 15.999}[x])
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    return s


def jax_system(mdir):
    mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
    import molinkforce
    meta = json.load(open(os.path.join(mdir, "meta.json")))
    s = base_system()
    nb = mm.NonbondedForce()  # 参数全 0，只为让 OpenMM 建邻居表
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(0.6)
    for _ in sym:
        nb.addParticle(0.0, 0.1, 0.0)
    s.addForce(nb)
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(os.environ["MOLINK_JAX_MLP_LIB"])
    f.setModuleConfig(json.dumps({"plugin": os.environ["MOLINK_PJRT_PLUGIN"], "executable": os.path.join(mdir, "model.pjrt"),
                                  "meta": os.path.join(mdir, "meta.json")}))
    f.addNeighborList("dpa4", list(range(len(sym))), [], meta["rcut_nm"])
    f.setForceGroup(1)
    s.addForce(f)
    return s


def deepmd_system(pt2):
    import openmm_nativeml as nml
    s = base_system()
    f = nml.DeepmdForce(pt2, sym, charge=0, multiplicity=1, periodic=True)
    f.setForceGroup(1)
    s.addForce(f)
    return s


def context(kind, path, integ):
    s = jax_system(path) if kind == "jax" else deepmd_system(path)
    ctx = mm.Context(s, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
    ctx.setPositions(o["md/pos"])
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 2026)
    return ctx


def check(full, c2):
    fails = 0
    for tag, pos in (("cubic", c["cubic/pos"]), ("md", o["md/pos"])):
        res = {}
        for name, d in (("full", full), ("c2", c2)):
            out = []
            for _ in range(3):
                ctx = mm.Context(jax_system(d), mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
                ctx.setPositions(pos)
                st = ctx.getState(getEnergy=True, getForces=True, groups={1})
                out.append((st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM))))
                del ctx
            ne = max(abs(out[a][0] - out[b][0]) for a in range(3) for b in range(a + 1, 3))
            nf = max(float(np.abs(out[a][1] - out[b][1]).max()) for a in range(3) for b in range(a + 1, 3))
            ref = np.load(os.path.join(d, f"cpu_ref_{tag}.npz"))
            de_ref = max(abs(x[0] - float(ref["E"])) for x in out)
            df_ref = max(float(np.abs(x[1] - ref["F"]).max()) for x in out)
            print(f"  {tag} {name}: E {out[0][0]:.6f}; noise dE {ne:.3g} dF {nf:.3g}; vs CPU f32 ref max|dE| {de_ref:.3g} "
                  f"max|dF| {df_ref:.3g} (max|F| {np.abs(ref['F']).max():.4g})", flush=True)
            res[name] = (out, ne, nf)
        (oc, nec, nfc), (on, nen, nfn) = res["c2"], res["full"]
        de = max(abs(a[0] - b[0]) for a in oc for b in on)
        df = max(float(np.abs(a[1] - b[1]).max()) for a in oc for b in on)
        ok = de <= 2 * max(nec, nen) and df <= 2 * max(nfc, nfn)
        fails += 0 if ok else 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {tag}: compact vs full max|dE| {de:.3g} max|dF| {df:.3g} "
              f"(2x noise: {2 * max(nec, nen):.3g} / {2 * max(nfc, nfn):.3g})", flush=True)
    print(f"failures: {fails}", flush=True)
    return fails


def timing(kind, path):
    integ = mm.VerletIntegrator(0.0005)
    ctx = context(kind, path, integ)
    integ.step(20)
    ctx.getState(getEnergy=True)
    per = []
    for _ in range(3):
        t = time.perf_counter()
        integ.step(100)
        ctx.getState(getEnergy=True)
        per.append((time.perf_counter() - t) / 100 * 1e3)
    e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ)
    print(f"[time] {kind} {os.path.basename(path.rstrip('/'))}: " + ", ".join(f"{x:.3f}" for x in per)
          + f" ms/step (median {float(np.median(per)):.3f}); E after 320 steps {e:.4f}", flush=True)


def nsys(kind, path):
    cuda = ctypes.CDLL("libcuda.so.1")
    integ = mm.VerletIntegrator(0.0005)
    ctx = context(kind, path, integ)
    integ.step(20)
    ctx.getState(getEnergy=True)
    print(f"[nsys] cuProfilerStart rc={cuda.cuProfilerStart()}", flush=True)
    t = time.perf_counter()
    integ.step(NSTEPS)
    ctx.getState(getEnergy=True)
    dt = (time.perf_counter() - t) / NSTEPS * 1e3
    print(f"[nsys] cuProfilerStop rc={cuda.cuProfilerStop()}; {NSTEPS} steps {dt:.3f} ms/step under nsys", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check":
        sys.exit(1 if check(sys.argv[2], sys.argv[3]) else 0)
    elif mode == "time":
        timing(sys.argv[2], sys.argv[3])
    elif mode == "nsys":
        nsys(sys.argv[2], sys.argv[3])
