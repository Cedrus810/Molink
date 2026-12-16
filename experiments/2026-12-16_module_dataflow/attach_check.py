"""module_graph 入口端到端(2026-12-16):molink.forces.attach 建出 MOLINKForce(消费者在前、几何生产者在后),
对 CustomExternalForce 参照(同一势能);坏图在 attach 时以 ValueError 报出(还没建 Context)。
用法:attach_check.py <libmolink_dataflow_probe_cuda.so> <instance_out.json>"""
import json
import sys

import numpy as np
import openmm as mm
import yaml

from molink.forces import attach

LIB, INST = sys.argv[1], sys.argv[2]
N, K1, K2 = 64, 50.0, 30.0
manifest = yaml.safe_load(open("/home/ruigengji/molink/molink/forces/manifests/module_graph.yaml"))
inst = {"force_group": 1,
        "shared_buffers": [{"name": "geom_r", "dtype": "float32", "count": {"per_atom": 4}}],
        "modules": [{"library": LIB, "config": {"role": "harm", "buffer": "geom_r", "k": K1}, "inputs": ["geom_r"]},
                    {"library": LIB, "config": {"role": "harm", "buffer": "geom_r", "k": K2}, "inputs": ["geom_r"]},
                    {"library": LIB, "config": {"buffer": "geom_r", "role": "geom"}, "outputs": ["geom_r"],
                     "produces_forces": False}]}
json.dump(inst, open(INST, "w"), indent=1)
s = mm.System()
for _ in range(N):
    s.addParticle(12.0)
idx = attach(s, manifest, inst)
c = mm.CustomExternalForce("0.5*kk*(x^2+y^2+z^2)")
c.addGlobalParameter("kk", K1 + K2)
for i in range(N):
    c.addParticle(i, [])
c.setForceGroup(3)
s.addForce(c)
import molinkforce  # noqa: E402
f = molinkforce.MOLINKForce.cast(s.getForce(idx[0]))
print("module order", f.getModuleOrder())
ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
fails = 0
for seed in (5, 6):
    ctx.setPositions(np.random.default_rng(seed).uniform(-1.5, 1.5, (N, 3)))
    a = ctx.getState(getForces=True, getEnergy=True, groups={1})
    r = ctx.getState(getForces=True, getEnergy=True, groups={3})
    fa, fr = a.getForces(asNumpy=True)._value, r.getForces(asNumpy=True)._value
    rel = float(np.max(np.abs(fa - fr)) / np.max(np.abs(fr)))
    ok = rel <= 1e-5
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] seed {seed}: max |dF| / max |F| = {rel:.2e}, E = {a.getPotentialEnergy()._value!r} "
          f"vs {r.getPotentialEnergy()._value!r}")
bad = json.loads(json.dumps(inst))
bad["modules"][2]["outputs"] = []        # 没人写 geom_r
try:
    sb = mm.System()
    for _ in range(N):
        sb.addParticle(12.0)
    attach(sb, manifest, bad)
    print("[FAIL] bad graph accepted")
    fails += 1
except ValueError as e:
    ok = "which no module writes" in str(e)
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] bad graph: {e}")
sys.exit(1 if fails else 0)
