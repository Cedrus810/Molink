"""M-B 性能冒烟(docs/MULTI_MODULE_FORCE_DESIGN.md §4 A7, §5 第 5 步):一个 Force 挂 K 个模块 vs K 个分开的 Force。

由 experiments/2026-11-20_mb_step0_kforce/kforce_perf.py 改来:同一体系、同一配对计时与 bootstrap 方法。
体系:DHFR(openmmtools JAC;PME 0.9 nm,HBonds,LangevinMiddle 300 K / 1 ps^-1 / 2 fs),CUDA,--precision。

配置(K 取 --K):
  base       不挂 MOLINKForce
  sep_K      K 个分开的 abi_probe Force(同第 0 步的 probe_K)
  multi_K    一个 Force,K 个 abi_probe 模块(addModule)
  sepc_K     sep_K,每个 Force 声明同一张邻居表(A = L 个蛋白重原子,B = 全部水氧,d = 0.6 nm;模块不用它)
  multic_K   multi_K,每个模块声明同一张邻居表(去重后只转换一次)
计时前核对:multi_K 与 sep_K、multic_K 与 sepc_K 的 group 1 能量与力逐位相同。
不可续跑(短跑,从头重跑)。
"""
import argparse
import json
import os
import random
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--precision", default="mixed")
    ap.add_argument("--L", type=int, default=64)
    ap.add_argument("--K", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--dmax", type=float, default=0.6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "mb_perf.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    t_import = time.time()
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    import openmmtools

    import molinkforce
    t_import = time.time() - t_import

    loaded = mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
    assert any("OpenMMMOLINKCuda" in n for n in loaded), loaded
    data = os.path.join(os.path.dirname(openmmtools.__file__), "data")
    prm = app.AmberPrmtopFile(os.path.join(data, "dhfr", "JAC.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(data, "dhfr", "JAC.inpcrd"))
    topology = prm.topology
    make_system = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                                           constraints=app.HBonds)
    pos = np.array(crd.positions.value_in_unit(u.nanometer))
    box = np.array([[v.x, v.y, v.z] for v in crd.boxVectors.value_in_unit(u.nanometer)])
    n_atoms = make_system().getNumParticles()
    residues = list(topology.residues())
    prot = [r for r in residues if any(x.name == "CA" for x in r.atoms())]
    mid = prot[len(prot) // 2].index
    heavy = [x.index for r in prot if r.index >= mid for x in r.atoms() if x.element is not None and x.element.symbol != "H"]
    water_o = [x.index for r in residues if r.name in ("HOH", "WAT") for x in r.atoms()
               if x.element is not None and x.element.symbol == "O"]
    plat = mm.Platform.getPlatformByName("CUDA")
    log(f"START DHFR {n_atoms} atoms; {len(water_o)} water O; A from residue {mid}, {len(heavy)} heavy atoms available; "
        f"host {os.uname().nodename}; openmm {mm.__version__}; precision {a.precision}; L {a.L}; d_max {a.dmax}; "
        f"K {a.K}; rounds {a.rounds} x {a.steps} steps, warmup {a.warmup}; imports {t_import:.1f} s")

    def fill(f, m, conv):
        for p in ("k", "x0", "y0", "z0"):
            f.addPerParticleParameter(p, m)
        f.addGlobalParameter("s", 1.0, m)
        for _ in range(n_atoms):
            f.addParticle([0.0, 0.0, 0.0, 0.0], m)
        if conv:
            f.addNeighborList("pair", heavy[:a.L], water_o, a.dmax, m)

    def forces(kind, K):
        conv = kind in ("sepc", "multic")
        if kind in ("sep", "sepc"):
            out = []
            for _ in range(K):
                f = molinkforce.MOLINKForce("abi.module")
                f.setModuleLibrary(os.environ["MOLINK_ABI_PROBE_LIB"])
                fill(f, 0, conv)
                f.setForceGroup(1)
                out.append(f)
            return out
        f = molinkforce.MOLINKForce("abi.module")
        f.setModuleLibrary(os.environ["MOLINK_ABI_PROBE_LIB"])
        fill(f, 0, conv)
        for _ in range(K - 1):
            fill(f, f.addModule(os.environ["MOLINK_ABI_PROBE_LIB"], ""), conv)
        f.setForceGroup(1)
        return [f]

    def context(system, positions):
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261110)
        ctx = mm.Context(system, integ, plat, {"Precision": a.precision})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(positions)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 20261110)
        return ctx

    c0 = mm.Context(make_system(), mm.VerletIntegrator(0.001), plat, {"Precision": a.precision})
    c0.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    c0.setPositions(pos * u.nanometer)
    mm.LocalEnergyMinimizer.minimize(c0, 10.0, 200)
    minimized = c0.getState(getPositions=True).getPositions()
    del c0

    names = ["base"] + [f"{k}_{K}" for K in a.K for k in ("sep", "multi", "sepc", "multic")]
    ctxs = {}
    for n in names:
        t = time.time()
        system = make_system()
        if n != "base":
            kind, K = n.split("_")[0], int(n.split("_")[1])
            for f in forces(kind, K):
                system.addForce(f)
        ctxs[n] = context(system, minimized)
        log(f"built {n}: {time.time() - t:.1f} s")
    ok = True
    for K in a.K:
        for s_, m_ in (("sep", "multi"), ("sepc", "multic")):
            x = ctxs[f"{s_}_{K}"].getState(getEnergy=True, getForces=True, groups={1})
            y = ctxs[f"{m_}_{K}"].getState(getEnergy=True, getForces=True, groups={1})
            fx = np.array(x.getForces().value_in_unit(u.kilojoule_per_mole / u.nanometer))
            fy = np.array(y.getForces().value_in_unit(u.kilojoule_per_mole / u.nanometer))
            ex = x.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            ey = y.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            same = bool(np.array_equal(fx, fy)) and ex == ey
            log(f"check K={K} {s_} vs {m_}: group-1 energy {ex:.10g} / {ey:.10g}, forces bitwise "
                f"{'EQUAL' if same else 'DIFFERENT'}")
            ok = ok and same
    if not ok:
        raise SystemExit("multi-module and separate Forces differ before timing")
    for n in names:
        ctxs[n].getIntegrator().step(a.warmup)
        ctxs[n].getState(getVelocities=True)
    log("warmup done")
    rng = random.Random(20261110)
    ms = {n: [] for n in names}
    for r in range(a.rounds):
        order = names[:]
        rng.shuffle(order)
        for n in order:
            ctx = ctxs[n]
            ctx.getState(getVelocities=True)
            t = time.perf_counter()
            ctx.getIntegrator().step(a.steps)
            ctx.getState(getVelocities=True)
            ms[n].append(1e3 * (time.perf_counter() - t) / a.steps)
        log(f"round {r + 1}/{a.rounds}: " + ", ".join(f"{n} {ms[n][-1]:.4f}" for n in names))
    boot = np.random.default_rng(20261110)
    summary = {}
    for ref in ("base",):
        refv = np.array(ms[ref])
        for n in names:
            v = np.array(ms[n])
            d = v - refv
            bs = [boot.choice(d, len(d)).mean() for _ in range(2000)]
            summary.setdefault(n, {"median_ms": float(np.median(v))})[f"vs_{ref}_ms"] = \
                [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            log(f"{n:12s} median {np.median(v):.4f} ms/step  vs {ref:6s} {d.mean():+.4f} "
                f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] ms")
    json.dump({"args": vars(a), "ms": ms, "summary": summary}, open(os.path.join(a.out, "mb_perf.json"), "w"),
              indent=1)
    log("DONE")


if __name__ == "__main__":
    main()
