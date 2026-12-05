"""续跑分叉的对照组（fulda 5090；用户 2026-11-27"你直接 写 fulda  别用 180 冒"）。

180 的 probe_resume.py 已表明：纯 OpenMM（PTP1B closed，mixed，DeterministicForces）直接跑的 Context A 与
从 A 的 checkpoint 新建的 Context B，读回后位置逐位相同，但续跑第 1 步就差 ~1e-8 nm（Langevin 和 Verlet 都一样）。
这里三组对照，每组两个 Context 同步各走 1 步、每步比位置和速度（逐位），共 M 步，报第一个不同的步：
  C1 两个都从头跑（同 seed）：基线，OpenMM 本身是否逐位确定
  C2 两个都从同一 checkpoint 新建：读回以后是否逐位确定
  C3 A 从头跑到 N1、写 checkpoint，然后 A 自己也 loadCheckpoint(同一份)；B 新建并 loadCheckpoint：
     若 A、B 此后逐位相同 → "读 checkpoint 这个动作本身"改变了内部状态（直接跑从没读过，所以和续跑不同）
  C4 同 C3 但 A 不自读（= 180 那组），作对照
另外对 C4 记下读回瞬间 A、B 的速度是否逐位相同。积分器 LangevinMiddle 与 Verlet；N1 = 500。
用法：probe_controls.py <out.txt> [M]
"""
import sys
import time

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

SYS = "/home/ruigengji/openmm-ES/experiments/2026-11-22_ptp1b_system/closed"
OUT = sys.argv[1]
M = int(sys.argv[2]) if len(sys.argv) > 2 else 100
N1 = 500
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


def fresh(kind):
    c = context(kind)
    c.setPositions(pos)
    c.setVelocitiesToTemperature(310 * u.kelvin, 21261401)
    return c


def pv(c):
    s = c.getState(getPositions=True, getVelocities=True)
    return s.getPositions(asNumpy=True)._value, s.getVelocities(asNumpy=True)._value


def lockstep(a, b):
    pa, va = pv(a)
    pb, vb = pv(b)
    start = (np.array_equal(pa, pb), np.array_equal(va, vb))
    for k in range(1, M + 1):
        a.getIntegrator().step(1)
        b.getIntegrator().step(1)
        pa, va = pv(a)
        pb, vb = pv(b)
        if not (np.array_equal(pa, pb) and np.array_equal(va, vb)):
            return start, k, float(np.abs(pa - pb).max())
    return start, None, 0.0


for kind in ("langevin", "verlet"):
    for name in ("C1 both fresh", "C2 both loaded", "C3 A reloads itself", "C4 A never loads"):
        t0 = time.time()
        if name.startswith("C1"):
            a, b = fresh(kind), fresh(kind)
            a.getIntegrator().step(N1)
            b.getIntegrator().step(N1)
        else:
            src = fresh(kind)
            src.getIntegrator().step(N1)
            chk = src.createCheckpoint()
            if name.startswith("C2"):
                a, b = context(kind), context(kind)
                a.loadCheckpoint(chk)
                b.loadCheckpoint(chk)
                del src
            else:
                a = src
                if name.startswith("C3"):
                    a.loadCheckpoint(chk)
                b = context(kind)
                b.loadCheckpoint(chk)
        (p0, v0), first, d = lockstep(a, b)
        say(f"{kind:8s} {name:20s}: at start positions equal {p0}, velocities equal {v0}; first differing step: "
            f"{'none in ' + str(M) if first is None else '+' + str(first) + f' (max|dx| {d:.3g} nm)'}  ({time.time() - t0:.0f} s)")
        del a, b
log.close()
