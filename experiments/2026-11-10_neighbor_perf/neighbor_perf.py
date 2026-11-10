"""Speed of the abi.module neighbor list (docs/NEIGHBOR_LIST_DESIGN.md; user 2026-11-10: "跑起来").

Method as experiments/2026-11-03_perf_overview/perf_overview.py: one process, all Contexts side by side, every round runs
every configuration once in a shuffled order, wall time of integrator.step(N) bracketed by getState(getVelocities); per
configuration the median ms/step and, paired per round against `base`, the mean overhead with a bootstrap 95 % interval.
System: DHFR (openmmtools JAC; PME 0.9 nm, HBonds, LangevinMiddle 300 K / 1 ps^-1 / 2 fs), CUDA, --precision.

The pair term is abi_probe's taper potential U = eps * sum (1 - r^2/d^2)^2 over pairs (a, b), a in A, b in B, r < d = 0.6 nm,
summed in 64-bit fixed point. A = L contiguous protein heavy atoms from the middle residue on, B = all water oxygens:
the shape of openmm-ES's hydration CV (few solute atoms x all waters). The probe's restraint term has k = 0 everywhere.

Configurations (per L in --L)
  base         no MOLINKForce
  probe0       abi_probe without pair term or neighbor list (gather / module / scatter floor)
  conv_L       probe0 + neighbor list declared: the runtime converts OpenMM's list every step, the module ignores it
  list_L       probe with the pair term on the neighbor list
  brute_L      probe with the pair term over all L x |B| pairs (no neighbor list)
Before timing, the group-1 energy of list_L and brute_L must be equal (same pair set within d, fixed-point sums).

    PYTHONPATH=<build>/cuda/python OPENMM_KOKKOS_PLUGIN_DIR=<build>/cuda/plugins MOLINK_ABI_PROBE_LIB=<build>/abi_probe/...so \\
    python neighbor_perf.py --out DIR [--rounds 10 --steps 2000 --L 25 64 256]
Not resumable (a short run; rerun from scratch).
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
    ap.add_argument("--L", type=int, nargs="+", default=[25, 64, 256])
    ap.add_argument("--dmax", type=float, default=0.6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "neighbor_perf.log"), "a")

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
        f"rounds {a.rounds} x {a.steps} steps, warmup {a.warmup}; imports {t_import:.1f} s")

    def probe(L, kind):
        f = molinkforce.MOLINKForce("abi.module")
        f.setModuleLibrary(os.environ["MOLINK_ABI_PROBE_LIB"])
        for p in ("k", "x0", "y0", "z0"):
            f.addPerParticleParameter(p)
        f.addGlobalParameter("s", 1.0)
        for _ in range(n_atoms):
            f.addParticle([0.0, 0.0, 0.0, 0.0])
        f.setForceGroup(1)
        if kind == "probe0":
            return f
        grp_a = heavy[:L]
        if kind in ("list", "brute"):
            f.setModuleConfig(json.dumps({"pair": {"mode": "taper", "eps": 3.5, "d_max": a.dmax,
                                                   "brute": kind == "brute", "a": grp_a, "b": water_o}}))
        if kind in ("conv", "list"):
            f.addNeighborList("pair", grp_a, water_o, a.dmax)
        return f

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

    names = ["base", "probe0"] + [f"{k}_{L}" for L in a.L for k in ("conv", "list", "brute")]
    ctxs = {}
    for n in names:
        t = time.time()
        system = make_system()
        if n != "base":
            kind, L = (n, 0) if n == "probe0" else (n.split("_")[0], int(n.split("_")[1]))
            system.addForce(probe(L, kind))
        ctxs[n] = context(system, minimized)
        log(f"built {n}: {time.time() - t:.1f} s")
    ok = True
    for L in a.L:
        el = ctxs[f"list_{L}"].getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        eb = ctxs[f"brute_{L}"].getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        log(f"check L={L}: group-1 energy list {el:.10g} brute {eb:.10g} {'EQUAL' if el == eb else 'DIFFERENT'}")
        ok = ok and el == eb and el > 0
    if not ok:
        raise SystemExit("list and brute differ before timing")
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
    for ref in ("base", "probe0"):
        refv = np.array(ms[ref])
        for n in names:
            v = np.array(ms[n])
            d = v - refv
            bs = [boot.choice(d, len(d)).mean() for _ in range(2000)]
            summary.setdefault(n, {"median_ms": float(np.median(v))})[f"vs_{ref}_ms"] = \
                [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            log(f"{n:12s} median {np.median(v):.4f} ms/step  vs {ref:6s} {d.mean():+.4f} "
                f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] ms")
    json.dump({"args": vars(a), "ms": ms, "summary": summary}, open(os.path.join(a.out, "neighbor_perf.json"), "w"),
              indent=1)
    log("DONE")


if __name__ == "__main__":
    main()
