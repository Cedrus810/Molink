"""`molink run` 的 --driver(2026-12-16,本地 MetaD 端到端):8 粒子链(只有键,非周期),LangevinMiddle 300 K,
CUDA mixed + DeterministicForces(续跑逐位比较用),每段 50 步。"""
import numpy as np
import openmm as mm
import openmm.unit as u

N = 8


def build(manifest, instance):
    system = mm.System()
    for _ in range(N):
        system.addParticle(12.0 * u.dalton)
    bonds = mm.HarmonicBondForce()
    for i in range(N - 1):
        bonds.addBond(i, i + 1, 0.25, 1000.0)
    system.addForce(bonds)
    x = np.zeros((N, 3))
    x[:, 0] = np.linspace(0.0, 0.25 * (N - 1), N)
    x[:, 1] = 0.05 * np.arange(N)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 5 / u.picosecond, 0.002 * u.picosecond)
    integ.setRandomNumberSeed(20261216)
    return {"system": system, "positions": x, "integrator": integ, "platform": "CUDA",
            "properties": {"Precision": "mixed", "DeterministicForces": "true"},
            "temperature": 300.0, "seed": 11, "report_interval": 50}
