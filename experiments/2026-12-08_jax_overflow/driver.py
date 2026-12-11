"""`molink run --driver` 用：MD 侧 = md_system.xml（306 个 O/H 粒子 + 盒子，无力）+ cubic 坐标，Verlet 0.5 fs，CUDA mixed。"""
import os

import numpy as np
import openmm as mm

HERE = "/home/ruigengji/molink/experiments/2026-12-07_h2_force_admission"


def build(manifest, instance):
    s = mm.XmlSerializer.deserialize(open(os.path.join(HERE, "md_system.xml")).read())
    pos = np.load("/home/ruigengji/molink/experiments/2026-11-19_dpa4_openmm/inputs/cubic_pos.npy")
    return {"system": s, "positions": pos, "integrator": mm.VerletIntegrator(0.0005), "platform": "CUDA",
            "properties": {"Precision": "mixed"}, "temperature": 300.0, "seed": 2026, "report_interval": 50}
