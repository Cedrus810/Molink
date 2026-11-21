"""jax_dpa4（DPA4-Mini，JAX 导出 + PJRT）在真 OpenMM（CUDA）里的验收（docs/JAX_MLP_DESIGN.md 第 3 步）。

对照数据：OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks（deepmd Python 参照 ref.npz；构型 cfg.npz、omm.npz）。
噪声尺度 rep：该实验 README 的"插件对同一构型重复计算之差"（DeepmdForce，mixed）。

子命令:
  single  各构型单点（mixed；cubic 另跑 double）：与 deepmd 参照、与同一导出在 CPU 上 float32 坐标的结果比；
          判据（Claude 拟定）：GPU 与参照之差 ≤ 2 × max(CPU float32 与参照之差, rep)，能量、力各自判。
  nve     cubic 306 原子，Verlet，从 MD 后构型出发，300 K 初速（seed 2026），每 10 步记总能量 -> npz。
  timing  cubic：Verlet 0.5 fs，预热 20 步后计时 N 步，ms/步。
环境: PYTHONPATH=<build>/cuda/python, OPENMM_KOKKOS_PLUGIN_DIR=<build>/cuda/plugins,
      MOLINK_JAX_DPA4_LIB, MOLINK_PJRT_PLUGIN；--models 下有 water2 / cubic / triclinic 三个目录（model.pjrt、meta.json、cpu_ref_*.npz）
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import openmm as mm
import openmm.unit as u

import molinkforce

PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
KJ = u.kilojoule_per_mole
KJNM = u.kilojoule_per_mole / u.nanometer
REP = {"cubic": (5.4e-4, 4.7e-3), "triclinic": (8.4e-4, 4.1e-3), "edge_in": (4.5e-5, 5.5e-4),
       "edge_out": (1.8e-7, 8.0e-4), "md": (5.4e-4, 4.7e-3)}  # (|dE|, max|dF|)，md 用 cubic 的
failures = 0


def check(ok, what):
    global failures
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}", flush=True)
    failures += 0 if ok else 1


def build(sym, box, model_dir, nb_cutoff=0.6):
    meta = json.load(open(os.path.join(model_dir, "meta.json")))
    s = mm.System()
    for x in sym:
        s.addParticle({"H": 1.008, "O": 15.999}.get(x, 12.0))
    if box is not None:
        s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    nb = mm.NonbondedForce()  # 只为让 OpenMM 建邻居表；参数全 0，不贡献能量
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic if box is not None else mm.NonbondedForce.CutoffNonPeriodic)
    nb.setCutoffDistance(nb_cutoff)
    for _ in sym:
        nb.addParticle(0.0, 0.1, 0.0)
    nb.setForceGroup(0)
    s.addForce(nb)
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(os.environ["MOLINK_JAX_DPA4_LIB"])
    f.setModuleConfig(json.dumps({"plugin": os.environ["MOLINK_PJRT_PLUGIN"],
                                  "executable": os.path.join(model_dir, "model.pjrt"),
                                  "meta": os.path.join(model_dir, "meta.json")}))
    f.addNeighborList("dpa4", list(range(len(sym))), [], meta["rcut_nm"])
    f.setForceGroup(1)
    s.addForce(f)
    return s


def group1(ctx):
    st = ctx.getState(getEnergy=True, getForces=True, groups={1})
    return st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM))


def load_cases():
    c = np.load(os.path.join(PHASEA, "cfg.npz"))
    o = np.load(os.path.join(PHASEA, "omm.npz"))

    def case(t):
        return [str(x) for x in c[f"{t}/sym"]], c[f"{t}/pos"], (c[f"{t}/box"] if bool(c[f"{t}/periodic"]) else None)

    cases = {t: case(t) for t in ("edge_in", "edge_out", "cubic", "triclinic")}
    sym, _, box = cases["cubic"]
    cases["md"] = (sym, o["md/pos"], box)
    return cases


def cmd_single(a, cuda):
    ref = np.load(os.path.join(PHASEA, "ref.npz"))
    cases = load_cases()
    model_of = {"edge_in": "water2", "edge_out": "water2", "cubic": "cubic", "md": "cubic", "triclinic": "triclinic"}
    runs = [(t, "mixed") for t in ("edge_in", "edge_out", "cubic", "triclinic", "md")] + [("cubic", "double")]
    print("[single] GPU jax_dpa4 vs deepmd reference (ref) and vs same export on CPU float32 (cpu)", flush=True)
    for tag, prec in runs:
        sym, pos, box = cases[tag]
        mdir = os.path.join(a.models, model_of[tag])
        t0 = time.perf_counter()
        ctx = mm.Context(build(sym, box, mdir), mm.VerletIntegrator(0.0005), cuda, {"Precision": prec})
        tc = time.perf_counter() - t0
        ctx.setPositions(pos)
        e, f = group1(ctx)
        e2, f2 = group1(ctx)
        cpu = np.load(os.path.join(mdir, f"cpu_ref_{tag}.npz"))
        er, fr = float(ref[f"{tag}/E"]), ref[f"{tag}/F"]
        de_ref, df_ref = abs(e - er), float(np.max(np.abs(f - fr)))
        de_cpu, df_cpu = abs(e - float(cpu["E"])), float(np.max(np.abs(f - cpu["F"])))
        de_c, df_c = abs(float(cpu["E"]) - er), float(np.max(np.abs(cpu["F"] - fr)))
        rep_e, rep_f = REP[tag]
        print(f"  {tag:9s} {prec:6s}: Context {tc:.1f}s | vs ref |dE| {de_ref:.3g} max|dF| {df_ref:.3g} | vs cpu |dE| "
              f"{de_cpu:.3g} max|dF| {df_cpu:.3g} | cpu vs ref {de_c:.3g} / {df_c:.3g} | rep {rep_e:.2g} / {rep_f:.2g} | "
              f"repeat |dE| {abs(e2 - e):.3g} max|dF| {float(np.max(np.abs(f2 - f))):.3g} | max|F| "
              f"{float(np.max(np.abs(fr))):.3g}", flush=True)
        check(de_ref <= 2 * max(de_c, rep_e) and df_ref <= 2 * max(df_c, rep_f),
              f"{tag} {prec}: GPU-vs-ref within 2x max(cpu-vs-ref, rep)")
        del ctx


def cmd_nve(a, cuda):
    cases = load_cases()
    sym, pos, box = cases["md"]
    ctx = mm.Context(build(sym, box, os.path.join(a.models, "cubic")), mm.VerletIntegrator(a.dt * u.femtoseconds),
                     cuda, {"Precision": "mixed"})
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 2026)
    integ = ctx.getIntegrator()
    rec = []
    t0 = time.perf_counter()
    for k in range(0, a.steps + 1, 10):
        if k:
            integ.step(10)
        st = ctx.getState(getEnergy=True)
        rec.append((k, st.getPotentialEnergy().value_in_unit(KJ), st.getKineticEnergy().value_in_unit(KJ)))
    wall = time.perf_counter() - t0
    r = np.array(rec)
    tot = r[:, 1] + r[:, 2]
    np.savez(a.out, step=r[:, 0], pe=r[:, 1], ke=r[:, 2], dt_fs=a.dt, wall=wall)
    print(f"[nve] dt {a.dt} fs, {a.steps} steps ({a.steps * a.dt / 1000:.2f} ps): total E {tot[0]:.3f} -> {tot[-1]:.3f} "
          f"(drift {tot[-1] - tot[0]:+.3f}), std {tot.std():.3f} kJ/mol, mean KE {r[:, 2].mean():.1f}; "
          f"finite {bool(np.all(np.isfinite(tot)))}; wall {wall:.1f}s ({wall / max(a.steps, 1) * 1e3:.2f} ms/step incl. "
          f"energy every 10)", flush=True)


def cmd_timing(a, cuda):
    cases = load_cases()
    sym, pos, box = cases["md"]
    ctx = mm.Context(build(sym, box, os.path.join(a.models, "cubic")), mm.VerletIntegrator(0.0005), cuda,
                     {"Precision": "mixed"})
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 2026)
    integ = ctx.getIntegrator()
    integ.step(20)
    ctx.getState(getEnergy=True)
    t0 = time.perf_counter()
    integ.step(a.steps)
    ctx.getState(getEnergy=True)
    dt = (time.perf_counter() - t0) / a.steps
    print(f"[timing] jax_dpa4 cubic 306 atoms, mixed: {dt * 1e3:.2f} ms/step ({a.steps} steps)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["single", "nve", "timing"])
    ap.add_argument("--models", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--out", default="nve.npz")
    a = ap.parse_args()
    mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
    cuda = mm.Platform.getPlatformByName("CUDA")
    print(f"OpenMM {mm.Platform.getOpenMMVersion()} | LD_PRELOAD {os.environ.get('LD_PRELOAD', '(none)')}", flush=True)
    {"single": cmd_single, "nve": cmd_nve, "timing": cmd_timing}[a.cmd](a, cuda)
    print(f"failures: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"EXCEPTION: {exc}")
        sys.exit(1)
