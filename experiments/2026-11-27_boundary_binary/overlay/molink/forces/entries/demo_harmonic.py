"""演示 / 测试用的 `openmm_force` builder：每个粒子一个谐和约束 0.5·k·|r − r0|²（CustomExternalForce）。

只为让 `molink run` 的 force_provider 路径不依赖生产模型也能端到端测试（同 molink/runtime/demo.py 的定位），不是物理模块。
实例键：k（kJ/mol/nm²，默认 100）、x0（nm，默认 0：约束到原点所在的 yz 平面上 x=0）。
"""
from __future__ import annotations


def build(instance: dict, system):
    import openmm as mm
    k = float(instance.get("k", 100.0))
    x0 = float(instance.get("x0", 0.0))
    f = mm.CustomExternalForce("0.5*demo_k*(x-demo_x0)^2")
    f.addGlobalParameter("demo_k", k)
    f.addGlobalParameter("demo_x0", x0)
    for i in range(system.getNumParticles()):
        f.addParticle(i, [])
    return f
