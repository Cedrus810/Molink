"""force_provider 声明（ADR-008）的纯 numpy 示例工厂：相邻粒子间谐和键 0.5·k·(r − r0)²。

build(config) -> fn(positions (N,3) nm, box (3,3) nm | None) -> (能量 kJ/mol, 力 (N,3) kJ/mol/nm)。
真实模块的工厂是 MOLINK 的 molink.forces.admission:evaluator（经 OpenMM Context 求值）；本文件只给 HamiltonianIR
自己的单元测试用。config 键：k（kJ/mol/nm²）、r0（nm）、defect（测试负对照用：
"flip_forces" 力取反、"anchor" 加一项拴在实验室 x=0 的外场、"noise" 每次调用能量加不同的扰动）。
2026-12-16 另加：offset（能量加一个常数，kJ/mol）配合 "offset_noise"（每次调用能量加 0.05 kJ/mol）、
"offset_drift"（加 0.5·Σx 的外场，力也带上），用来检查大的绝对能量不再掩盖能量误差（force_provider_gpu_v4）。
2026-12-22 另加：quantities=true 时 fn.quantities() 给出最近一次的维里 dE/dh 与每原子能量（MOLINK ABI v1）；负对照
"virial_sign"（维里取反）、"virial_antisym"（加一个改动盒矢量也看不出来的反对称分量）、"atom_energy_missing"（漏一个原子）。
"""
import numpy as np


def build(config):
    k, r0 = float(config.get("k", 500.0)), float(config.get("r0", 0.15))
    defect = config.get("defect")
    calls = [0]
    last = {}

    def fn(q, box):
        q = np.asarray(q, float)
        d = q[1:] - q[:-1]
        if box is not None:
            L = np.diag(np.asarray(box, float))
            d = d - np.round(d / L) * L
        r = np.linalg.norm(d, axis=1)
        e = float(np.sum(0.5 * k * (r - r0) ** 2))
        g = (k * (r - r0) / r)[:, None] * d  # dE/d(q[i+1])
        f = np.zeros_like(q)
        f[1:] -= g
        f[:-1] += g
        if defect == "flip_forces":
            f = -f
        elif defect == "anchor":
            e += float(np.sum(0.5 * 10.0 * q[:, 0] ** 2))
            f[:, 0] -= 10.0 * q[:, 0]
        elif defect == "noise":
            calls[0] += 1
            e += 1e-9 * calls[0]
        elif defect == "offset_noise":
            calls[0] += 1
            e += 0.05 * calls[0]
        elif defect == "offset_drift":
            e += 0.5 * float(np.sum(q[:, 0]))
            f[:, 0] -= 0.5
        e += float(config.get("offset", 0.0))
        if config.get("quantities"):
            ae = np.zeros(len(q))
            eb = 0.5 * k * (r - r0) ** 2
            ae[1:] += 0.5 * eb
            ae[:-1] += 0.5 * eb
            v = None if box is None else np.linalg.inv(np.asarray(box, float)).T @ (d.T @ g)
            if defect == "virial_sign":
                v = -v
            elif defect == "virial_antisym":
                v[0, 1] += 100.0
            elif defect == "atom_energy_missing":
                ae[0] = 0.0
            last.update(virial=v, atom_energies=ae)
        return e, f

    if config.get("quantities"):
        fn.quantities = lambda: dict(last)
    return fn
