"""tests/test_forces_admission.py 的正对照 builder：相邻粒子间谐和键（CustomBondForce，只依赖距离，平移不变）。"""


def build(instance, system):
    import openmm as mm
    f = mm.CustomBondForce("0.5*pk*(r-pr0)^2")
    f.addGlobalParameter("pk", float(instance.get("k", 300.0)))
    f.addGlobalParameter("pr0", float(instance.get("r0", 0.2)))
    for i in range(system.getNumParticles() - 1):
        f.addBond(i, i + 1, [])
    return f
