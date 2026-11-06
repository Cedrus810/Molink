"""Rough performance overview of MOLINKForce on one card (user 2026-11-03: "做完了之后 整体 看看 大概性能").

Same method as openmm-ES's ledger (openmm-ES/experiments/2026-10-28_perf_ledger/ledger_protein.py): one process, all
Contexts side by side on the GPU, every round runs every configuration once in a shuffled order, wall time of
integrator.step(N) bracketed by getState(getVelocities); per configuration the median ms/step and, paired per round
against `base`, the mean overhead with a bootstrap 95 % interval. System: DHFR (openmmtools JAC; PME 0.9 nm, HBonds,
LangevinMiddle 300 K / 1 ps^-1 / 2 fs), CUDA, --precision.

Per-step configurations
  base               no bias
  native_pp          phi/psi harmonic umbrella as a native CustomCVForce (openmm-ES diagnostics.native_mirror)
  torch_pp           the same bias as openmm-ES path A TorchForce, CUDA Graphs on (PathABias)
  torch_trivial      a TorchForce that does almost nothing (the plugin's own floor), CUDA Graphs on
  molink_pp          the same bias through MOLINKForce("abi.module") + openmm-ES's C ABI module (env MOLINK_ABI_MODULE_LIB)
  native_restraint   harmonic position restraint on all CA atoms, CustomExternalForce, k = 1000
  molink_restraint   the same through MOLINKForce("kokkos.restraint") (default native_cuda variant)
All phi/psi configurations use the atoms resolved by openmm-ES (resolve) on the same topology.

Update costs (host wall time per call, median of --reps calls, each followed by getState so the upload has finished)
  setParameter       one Context.setParameter on molink_pp
  molink_table_10k   MOLINKForce.updateParametersInContext with one 10,000-value table (abi_probe, env
                     MOLINK_ABI_PROBE_LIB); this call also re-uploads the per-particle parameters (N x 5 doubles)
  molink_table_90k   the same with 90,000 values (a 300 x 300 grid)
  torch_table_100x100  openmm-ES path B PathBMetaD.set_values with its 100 x 100 periodic table
                     (setFunctionParameters + CustomCVForce.updateParametersInContext)

    PYTHONPATH=<molink build>/cuda/python:<openmm-ES>/src OPENMM_KOKKOS_PLUGIN_DIR=<molink build>/cuda/plugins \\
    MOLINK_ABI_MODULE_LIB=... MOLINK_ABI_PROBE_LIB=... python perf_overview.py --out DIR [--rounds 10 --steps 2000]
Not resumable (a short run; rerun from scratch).
"""
import argparse
import json
import os
import random
import time

import numpy as np

NAMES = ["base", "native_pp", "torch_pp", "torch_trivial", "molink_pp", "native_restraint", "molink_restraint"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--precision", default="mixed")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "perf_overview.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        print(line, file=logf, flush=True)

    t_import = time.time()
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    import openmmtools
    import torch
    from openmmtorch import TorchForce

    import molinkforce
    from om_sampling.cv.selection import resolve
    from om_sampling.diagnostics.native_mirror import native_force
    from om_sampling.runtime.openmm_torchforce import PathABias, PathBMetaD
    from om_sampling.spec import BiasSpec, CVSpec, config_from_dict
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
    s0 = make_system()
    n_atoms = s0.getNumParticles()
    masses = np.array([s0.getParticleMass(i).value_in_unit(u.dalton) for i in range(n_atoms)])
    prot = [r for r in topology.residues() if any(x.name == "CA" for x in r.atoms())]
    ca = [x.index for r in prot for x in r.atoms() if x.name == "CA"]
    mid = prot[len(prot) // 2].index
    plat = mm.Platform.getPlatformByName("CUDA")
    log(f"START DHFR {n_atoms} atoms; phi/psi on residue {mid}; {len(ca)} CA atoms restrained; host {os.uname().nodename}; "
        f"GPU {torch.cuda.get_device_name(0)}; openmm {mm.__version__}; torch {torch.__version__}; precision {a.precision}; "
        f"rounds {a.rounds} x {a.steps} steps, warmup {a.warmup}; imports {t_import:.1f} s")

    kappa, at = [200.0, 150.0], [-1.2, 2.9]
    pp = [CVSpec("phi", "torsion", f"phi:{mid}", True, {}), CVSpec("psi", "torsion", f"psi:{mid}", True, {})]
    pp_bias = [BiasSpec("us", "harmonic", ("phi", "psi"), {"kappa": kappa, "at": at})]
    pp_atoms = [[int(i) for i in c.atoms] for c in resolve(pp, topology, n_atoms)]
    log(f"phi/psi atoms {pp_atoms}")

    def molink_pp():
        f = molinkforce.MOLINKForce("abi.module")
        f.setModuleLibrary(os.environ["MOLINK_ABI_MODULE_LIB"])
        f.setModuleConfig(json.dumps({"torsions": pp_atoms}))
        for name, v in zip(["kappa_phi", "kappa_psi", "at_phi", "at_psi"], kappa + at):
            f.addGlobalParameter(name, v)
        return f

    def restraint(native):
        if native:
            f = mm.CustomExternalForce("0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2")
            for p in ("k", "x0", "y0", "z0"):
                f.addPerParticleParameter(p)
            for i in ca:
                f.addParticle(i, [1000.0, *pos[i]])
            return f
        f = molinkforce.MOLINKForce("kokkos.restraint")
        f.setUsesPeriodicBoundaryConditions(True)
        k = np.zeros(n_atoms)
        k[ca] = 1000.0
        for i in range(n_atoms):
            f.addParticle([k[i], *pos[i]])
        return f

    def trivial():
        class Trivial(torch.nn.Module):
            def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor) -> torch.Tensor:
                return 1e-3 * positions[0, 0]

        f = TorchForce(torch.jit.script(Trivial()))
        f.setUsesPeriodicBoundaryConditions(True)
        f.setProperty("useCUDAGraphs", "true")
        return f

    def context(system, positions):
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(20261103)
        ctx = mm.Context(system, integ, plat, {"Precision": a.precision})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(positions)
        ctx.setVelocitiesToTemperature(300 * u.kelvin, 20261103)
        return ctx

    # Minimize once on the bare system; every configuration starts from these coordinates. (The 2026-11-03 smoke:
    # LocalEnergyMinimizer.minimize on a Context holding MOLINKForce("abi.module") raised "Specified a Platform for a
    # Context which does not support all required kernels"; cause not investigated.)
    c0 = mm.Context(make_system(), mm.VerletIntegrator(0.001), plat, {"Precision": a.precision})
    c0.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    c0.setPositions(pos * u.nanometer)
    mm.LocalEnergyMinimizer.minimize(c0, 10.0, 200)
    minimized = c0.getState(getPositions=True).getPositions()
    del c0

    def build(name):
        system = make_system()
        if name == "native_pp":
            system.addForce(native_force(resolve(pp, topology, n_atoms), pp_bias, masses))
        elif name == "torch_pp":
            PathABias(pp, pp_bias, system, topology, cuda_graphs=True)
        elif name == "torch_trivial":
            system.addForce(trivial())
        elif name == "molink_pp":
            system.addForce(molink_pp())
        elif name in ("native_restraint", "molink_restraint"):
            system.addForce(restraint(name == "native_restraint"))
        elif name != "base":
            raise ValueError(name)
        return context(system, minimized)

    ctxs = {}
    for n in NAMES:
        t = time.time()
        ctxs[n] = build(n)
        ctxs[n].getIntegrator().step(a.warmup)
        ctxs[n].getState(getVelocities=True)
        log(f"built + warmup {n}: {time.time() - t:.1f} s")
    rng = random.Random(20261103)
    ms = {n: [] for n in NAMES}
    for r in range(a.rounds):
        order = NAMES[:]
        rng.shuffle(order)
        for n in order:
            ctx = ctxs[n]
            ctx.getState(getVelocities=True)
            t = time.perf_counter()
            ctx.getIntegrator().step(a.steps)
            ctx.getState(getVelocities=True)
            ms[n].append(1e3 * (time.perf_counter() - t) / a.steps)
        log(f"round {r + 1}/{a.rounds}: " + ", ".join(f"{n} {ms[n][-1]:.4f}" for n in NAMES))
    boot = np.random.default_rng(20261103)
    base = np.array(ms["base"])
    summary = {}
    for n in NAMES:
        v = np.array(ms[n])
        d = v - base
        bs = [boot.choice(d, len(d)).mean() for _ in range(2000)]
        summary[n] = {"median_ms": float(np.median(v)), "overhead_mean_ms": float(d.mean()),
                      "overhead_ci95_ms": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        log(f"{n:18s} median {np.median(v):.4f} ms/step  overhead {d.mean():+.4f} "
            f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] ms")

    # ---- update costs ----
    def time_calls(fn, ctx):
        out = []
        for _ in range(a.reps):
            ctx.getState(getVelocities=True)
            t = time.perf_counter()
            fn()
            ctx.getState(getVelocities=True)
            out.append(1e6 * (time.perf_counter() - t))
        return float(np.median(out))

    upd = {}
    c = ctxs["molink_pp"]
    upd["setParameter_us"] = time_calls(lambda: c.setParameter("kappa_phi", 200.0), c)
    upd["getState_only_us"] = time_calls(lambda: None, c)
    for size in (10000, 90000):
        system = make_system()
        f = molinkforce.MOLINKForce("abi.module")
        f.setModuleLibrary(os.environ["MOLINK_ABI_PROBE_LIB"])
        for p in ("k", "x0", "y0", "z0", "g"):
            f.addPerParticleParameter(p)
        f.addGlobalParameter("s", 1.0)
        t_idx = f.addTable("w", [size])
        f.setTableValues(t_idx, [1.0] * size)
        for i in range(n_atoms):
            f.addParticle([0.0, *pos[i], 0.0])
        system.addForce(f)
        ctx = context(system, minimized)
        vals = [1.0] * size
        upd[f"molink_table_{size // 1000}k_us"] = time_calls(lambda: (f.setTableValues(t_idx, vals),
                                                                      f.updateParametersInContext(ctx)), ctx)
        del ctx
    mtd = config_from_dict({
        "cvs": [{"name": "phi", "kind": "torsion", "atoms": f"phi:{mid}"},
                {"name": "psi", "kind": "torsion", "atoms": f"psi:{mid}"}],
        "biases": [{"name": "mtd", "kind": "metad", "cvs": ["phi", "psi"], "sigma": [0.35, 0.35], "height": 1.2,
                    "pace": 500, "biasfactor": 6.0, "temperature": 300.0, "grid_min": ["-pi", "-pi"],
                    "grid_max": ["pi", "pi"], "grid_bin": [100, 100]}]})
    system = make_system()
    pa = PathABias(mtd.cvs, [], system, topology, readout_device="cpu")
    pb = PathBMetaD(pa, mtd.biases[0], system, cuda_graphs=True)
    ctx = context(system, minimized)
    vals = list(np.zeros(len(pb.values)))
    upd["torch_table_100x100_us"] = time_calls(lambda: pb.set_values(ctx, vals), ctx)
    upd["torch_table_values"] = len(pb.values)
    for k, v in upd.items():
        log(f"update {k}: {v}")

    json.dump({"per_step": summary, "raw_ms": ms, "update": upd, "n_atoms": n_atoms, "pp_atoms": pp_atoms,
               "precision": a.precision, "rounds": a.rounds, "steps": a.steps, "warmup": a.warmup,
               "import_s": t_import, "date": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(os.path.join(a.out, "perf_overview.json"), "w"), indent=1)
    log("DONE")


if __name__ == "__main__":
    main()
