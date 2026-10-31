"""T0 (docs/TODO.md §4.2): split startup wall time into stages.

Each path runs in a fresh interpreter (child), twice, so run 1 vs run 2 shows
how much the OS file cache (env lives on NFS) changes the picture. CPU only:
CUDA hidden, JAX on CPU, OpenMM Reference platform.

    python startup_probe.py            # parent: runs children, writes results.json
    python startup_probe.py --child a2 --spawn <epoch>   # internal
"""

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
WORKLOAD = os.path.join(ROOT, "bench", "workloads", "water_1k_v2")
MACE_MODEL = os.path.join(ROOT, "bench", "models", "mace_random_small.model")


class Clock:
    def __init__(self, spawn_epoch):
        self.stages = [("interpreter_start", time.time() - spawn_epoch)]
        self.t = time.perf_counter()

    def mark(self, name):
        now = time.perf_counter()
        self.stages.append((name, now - self.t))
        self.t = now


def child_a2(clk):
    import openmm as mm
    clk.mark("import openmm")
    import torch
    clk.mark("import torch")
    import openmmtorch  # noqa: F401
    clk.mark("import openmmtorch")
    import mace.modules  # noqa: F401
    clk.mark("import mace")
    from openmmml import MLPotential
    from openmm.app import PDBFile
    clk.mark("import openmmml")

    with open(os.path.join(WORKLOAD, "system.xml")) as fh:
        system = mm.XmlSerializer.deserialize(fh.read())
    with open(os.path.join(WORKLOAD, "state.xml")) as fh:
        state = mm.XmlSerializer.deserialize(fh.read())
    topology = PDBFile(os.path.join(WORKLOAD, "topology.pdb")).topology
    clk.mark("load workload")

    # same scoped weights_only relaxation as bench/run.py A2 (self-generated model)
    orig_load = torch.load
    torch.load = lambda *a, **k: orig_load(*a, **{"weights_only": False, **k})
    try:
        potential = MLPotential("mace", modelPath=MACE_MODEL)
        clk.mark("MLPotential(mace)")
        mixed = potential.createMixedSystem(topology, system, atoms=list(range(30)),
                                            forceGroup=1, returnEnergyType="energy")
        clk.mark("createMixedSystem")
    finally:
        torch.load = orig_load

    integ = mm.LangevinMiddleIntegrator(300 * mm.unit.kelvin, 1 / mm.unit.picosecond,
                                        0.001 * mm.unit.picoseconds)
    ctx = mm.Context(mixed, integ, mm.Platform.getPlatformByName("Reference"))
    clk.mark("Context(Reference)")
    ctx.setPositions(state.getPositions())
    ctx.setVelocities(state.getVelocities())
    ctx.setPeriodicBoxVectors(*state.getPeriodicBoxVectors(asNumpy=True))
    ctx.getState(getEnergy=True)
    clk.mark("first energy eval")
    integ.step(1)
    ctx.getState(getEnergy=True)
    clk.mark("step 1")
    integ.step(5)
    ctx.getState(getEnergy=True)
    clk.mark("steps 2-6 (5 steps)")


def child_jax(clk):
    import jax
    clk.mark("import jax")
    jax.devices()
    clk.mark("jax backend init")
    import jax.numpy as jnp
    f = jax.jit(lambda x: jnp.sum(jnp.sin(x) ** 2))
    x = jnp.ones((1000,))
    f(x).block_until_ready()
    clk.mark("first jit call (compile)")
    f(x).block_until_ready()
    clk.mark("second jit call")


def run_child(path, env):
    spawn = time.time()
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, __file__, "--child", path, "--spawn", repr(spawn)],
                       env=env, capture_output=True, text=True, timeout=900)
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        return {"path": path, "rc": p.returncode, "wall_s": wall, "stderr_tail": p.stderr[-2000:]}
    rec = json.loads(p.stdout.strip().splitlines()[-1])
    rec.update(path=path, rc=0, wall_s=wall)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child")
    ap.add_argument("--spawn", type=float)
    args = ap.parse_args()

    if args.child:
        clk = Clock(args.spawn)
        {"a2": child_a2, "jax": child_jax}[args.child](clk)
        print(json.dumps({"stages": clk.stages}))
        return 0

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu",
               OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8",
               PYTHONPATH=ROOT)
    results = {"host": os.uname().nodename, "python": sys.executable,
               "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runs": []}
    for path in ("a2", "jax"):
        for rep in (1, 2):
            rec = run_child(path, env)
            rec["rep"] = rep
            results["runs"].append(rec)
            print(json.dumps(rec), flush=True)
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
