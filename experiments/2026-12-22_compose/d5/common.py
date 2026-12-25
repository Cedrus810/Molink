import os

import numpy as np
import openmm as mm
import openmm.unit as u

ROOT = "<repo>"
SE = f"{ROOT}/experiments/2026-12-16_shared_edges"
M = f"{SE}/fulda/models"
KJ, KJNM = u.kilojoule_per_mole, u.kilojoule_per_mole / u.nanometer


def config(name):
    if name == "big":
        h = f"{SE}/big"
        return [str(s) for s in np.load(f"{h}/cfg.npz")["big/sym"]], np.load(f"{h}/big_box.npy"), np.load(f"{h}/big_pos.npy"), 0.5
    c = np.load("<home>/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
    return [str(x) for x in c["cubic/sym"]], c["cubic/box"], np.load(f"{ROOT}/experiments/2026-11-19_dpa4_openmm/inputs/cubic_pos.npy"), 0.6


def system(name):
    sym, box, _pos, rc = config(name)
    s = mm.System()
    for x in sym:
        s.addParticle({"H": 1.008, "O": 15.999}[x])
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(rc)
    for _ in sym:
        nb.addParticle(0.0, 0.1, 0.0)
    s.addForce(nb)
    return s


def driver(manifest, instance):
    """`molink run --driver common:driver`:306 原子水盒子。"""
    _sym, box, pos, _rc = config("cubic")
    integ = mm.LangevinMiddleIntegrator(300, 1.0, 0.0005)
    integ.setRandomNumberSeed(7)
    return {"system": system("cubic"), "positions": pos, "box": box, "integrator": integ,
            "platform": "CUDA", "properties": {"Precision": "mixed", "DeterministicForces": "true"}, "temperature": 300.0, "seed": 7}


def spec(dirs, n=2, **ex):
    return {"molink_compose": 1, "execution": ex,
            "components": [{"id": f"m{k}", "manifest": "jax_mlp", "instance": {"periodic": True, "model_dirs": dirs, "force_group": 1}}
                           for k in range(n)]}


def context(s, name, dt=0.0005):
    c = mm.Context(s, mm.VerletIntegrator(dt), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    c.setPositions(config(name)[2])
    return c


def energy_forces(ctx, g=1):
    st = ctx.getState(getEnergy=True, getForces=True, groups={g})
    return st.getPotentialEnergy().value_in_unit(KJ), np.asarray(st.getForces(asNumpy=True).value_in_unit(KJNM))
