"""`molink run` force_provider 的 MD 侧 driver：phaseA 的 MD 后构型（306 原子水，立方 1.5 nm），不含模块的力。
Verlet 0.5 fs，CUDA mixed，300 K 初速（seed 2026），每 100 步记一次（同 phaseA NVE 的设置）。"""
import numpy as np
import openmm as mm
import openmm.unit as u

PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"


def build(manifest, instance):
    c = np.load(f"{PHASEA}/cfg.npz")
    o = np.load(f"{PHASEA}/omm.npz")
    sym = [str(s) for s in c["cubic/sym"]]
    s = mm.System()
    for x in sym:
        s.addParticle({"H": 1.008, "O": 15.999}[x])
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in c["cubic/box"]])
    return {"system": s, "positions": o["md/pos"], "box": c["cubic/box"],
            "integrator": mm.VerletIntegrator(0.0005 * u.picosecond), "platform": "CUDA",
            "properties": {"Precision": "mixed"}, "temperature": 300.0, "seed": 2026, "report_interval": 100}
