"""直接跑 vs 从 checkpoint 续跑：纯 OpenMM（不挂 MOLINK、不挂 openmm-ES）是否逐位相同；不同的话，最早从哪一步开始。

来由：openmm-ES 发现 0.8.20 + 204854 的 G2 作业"直接跑 3,000 步"和"2,000 步续到 3,000 步"不同（第 2,000 步那帧逐位相同，
第 2,500 步那帧差约 2 Å）。用户 2026-11-27 对"要我去查这个续跑分叉的原因吗？"答"可以 告诉对面"。

体系：openmm-ES 的 PTP1B closed（system.xml + equil.pdb，48,652 原子，只读）。CUDA mixed，DeterministicForces。
做法：Context A 从头跑 N1 步 → createCheckpoint → 新建 System / 积分器（同一 seed）/ Context B → loadCheckpoint。
然后 A、B 每次各走 1 步，比位置（逐位），共走 M 步；记录第一个不同的步、此后每步的 max|dx|。
四种：积分器 LangevinMiddle / Verlet × N1 = 500（250 的倍数）/ 380。
用法：probe_resume.py <out.txt> [M]
"""
import sys
import time

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

SYS = "/home/ruigengji/openmm-ES/experiments/2026-11-22_ptp1b_system/closed"
OUT = sys.argv[1]
M = int(sys.argv[2]) if len(sys.argv) > 2 else 300
cuda = mm.Platform.getPlatformByName("CUDA")
xml = open(f"{SYS}/system.xml").read()
pos = app.PDBFile(f"{SYS}/equil.pdb").getPositions(asNumpy=True)
log = open(OUT, "w")


def say(s):
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


def integrator(kind):
    if kind == "langevin":
        i = mm.LangevinMiddleIntegrator(310 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        i.setRandomNumberSeed(20261401)
        return i
    return mm.VerletIntegrator(0.001 * u.picoseconds)


def context(kind):
    return mm.Context(mm.XmlSerializer.deserialize(xml), integrator(kind), cuda,
                      {"Precision": "mixed", "DeterministicForces": "true"})


def xyz(c):
    return c.getState(getPositions=True).getPositions(asNumpy=True)._value


for kind in ("langevin", "verlet"):
    for n1 in (500, 380):
        t0 = time.time()
        a = context(kind)
        a.setPositions(pos)
        a.setVelocitiesToTemperature(310 * u.kelvin, 21261401)
        a.getIntegrator().step(n1)
        chk = a.createCheckpoint()
        b = context(kind)
        b.loadCheckpoint(chk)
        same0 = np.array_equal(xyz(a), xyz(b))
        first, dmax = None, []
        for k in range(1, M + 1):
            a.getIntegrator().step(1)
            b.getIntegrator().step(1)
            d = float(np.abs(xyz(a) - xyz(b)).max())
            dmax.append(d)
            if d > 0 and first is None:
                first = k
        marks = ", ".join(f"+{k}: {dmax[k - 1]:.3g}" for k in (1, 10, 50, 100, 120, 125, 130, 200, 250, 260, M) if k <= M)
        say(f"{kind:8s} N1={n1}: positions equal right after load: {same0}; first differing step after resume: "
            f"{'none in ' + str(M) if first is None else '+' + str(first)}; max|dx| nm at {marks}  ({time.time() - t0:.0f} s)")
        del a, b
log.close()
