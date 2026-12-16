"""`molink run` 的 --driver(2026-12-16,KERNELCRAFT 入口端到端):molink.runtime.demo.build_force_provider_md 的 8 粒子链
(只有键,非周期),平台改成 CUDA(KERNELCRAFT 模块只在 CUDA 上跑)。"""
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
    return {"system": system, "positions": x, "integrator": mm.VerletIntegrator(0.002 * u.picosecond),
            "platform": "CUDA", "temperature": 300.0, "seed": 11, "report_interval": 50}
