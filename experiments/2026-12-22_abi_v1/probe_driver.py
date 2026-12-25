"""molink run 的 --driver:64 个自由粒子,只有探针的对势,CUDA mixed,每 50 步报告。"""
import numpy as np
import openmm as mm
import openmm.unit as u


def build(manifest, instance):
    s = mm.System()
    for _ in range(64):
        s.addParticle(12.0)
    return {"system": s, "positions": np.random.default_rng(5).uniform(-0.8, 0.8, (64, 3)), "integrator": mm.VerletIntegrator(0.001 * u.picosecond),
            "platform": "CUDA", "properties": {"Precision": "mixed"}, "temperature": 300.0, "seed": 11, "report_interval": 50}
