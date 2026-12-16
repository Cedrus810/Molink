"""`molink run` 的 --driver(2026-12-16,module_graph 端到端):64 个独立粒子(质量 12),只有 module_graph 的力
(两个谐和消费者 + 几何生产者,中心在原点),CUDA。"""
import numpy as np
import openmm as mm
import openmm.unit as u

N = 64


def build(manifest, instance):
    system = mm.System()
    for _ in range(N):
        system.addParticle(12.0 * u.dalton)
    x = np.random.default_rng(5).uniform(-1.5, 1.5, (N, 3))
    return {"system": system, "positions": x, "integrator": mm.VerletIntegrator(0.001 * u.picosecond),
            "platform": "CUDA", "properties": {"Precision": "mixed"}, "temperature": 300.0, "seed": 11,
            "report_interval": 50}
