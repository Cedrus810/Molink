"""同一坐标上 cueq 能量的运行间分布(openmm_dev,不 import jax):用于估计能量噪声。
在 <gpu.npz> 的 loop100 / loop500 坐标上,建 5 个 Context,每个求 20 次能量(每次 getState 重算),统计不同取值与极差。
用法:cueq_energy_spread.py <model_dir> <libmolink_jax_mlp.so> <gpu.npz> <out.json>
"""
import json
import sys

import numpy as np
import openmm as mm
import openmm.unit as u

from molink.jaxmlp.force import JaxForce, ensure_neighbor_source

MDIR, LIB, GPU, OUT = sys.argv[1:5]
c = np.load("/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
sym = [str(x) for x in c["cubic/sym"]]
box = c["cubic/box"]
g = np.load(GPU)
cuda = mm.Platform.getPlatformByName("CUDA")
out = {}
for tag in ("loop100", "loop500"):
    vals = []
    for k in range(5):
        s = mm.System()
        for x in sym:
            s.addParticle({"H": 1.008, "O": 15.999}[x])
        s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ensure_neighbor_source(s, 0.5, periodic=True)
        s.addForce(JaxForce(MDIR, module=LIB, force_group=1))
        ctx = mm.Context(s, mm.VerletIntegrator(0.0005), cuda, {"Precision": "mixed"})
        ctx.setPositions(g[f"{tag}/x"])
        for _ in range(20):
            vals.append(ctx.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        del ctx
    uniq, counts = np.unique(np.asarray(vals), return_counts=True)
    out[tag] = {"n": len(vals), "values": {repr(float(v)): int(n) for v, n in zip(uniq, counts)},
                "spread": float(uniq.max() - uniq.min())}
    print(tag, out[tag], flush=True)
out["jax_imported"] = "jax" in sys.modules
json.dump(out, open(OUT, "w"), indent=1)
