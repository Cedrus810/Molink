"""正常路径开销(2026-12-09):ABI 13 模块 vs ABI 14 模块(多了每步 4 字节守卫标志异步拷回 + 一个 event;盒子写 6 个数)。
体系同 module_check.py 的正交盒(64 个粒子,只有 MOLINKForce 一个力,融合计划、torsion_cse 关闭 = 默认),
每步耗时几乎全是发射开销,是最容易看出额外开销的情形。一个进程只测一个模块;run_timing.sh 交替起进程。
每个进程:预热 500 步,9 轮 × 2000 步,报每轮 ms/步 与中位数。不可续跑(冒烟级)。
"""
import argparse
import copy
import json
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from module_check import TRI, build  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--module", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--steps", type=int, default=2000)
    a = ap.parse_args()
    import openmm as mm
    import openmm.unit as u
    from om_sampling.runtime.molink_force import molinkforce
    from kernelcraft.runtime import force_region

    mf = molinkforce()
    box = np.diag(np.diag(TRI))
    spec, masses, x0 = build(np.diag(TRI), box)
    region = force_region.export(copy.deepcopy(spec), fuse=True)
    plan = os.path.join(a.out, f"plan_timing_{a.tag}_{os.getpid()}.txt")
    force_region.write_module_plan(region, plan)
    s = mm.System()
    for mass in masses:
        s.addParticle(float(mass))
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    f = mf.MOLINKForce("abi.module")
    f.setModuleLibrary(a.module)
    f.setModuleConfig(json.dumps({"plan_file": plan}))
    s.addForce(f)
    per_ = mm.CustomBondForce("0")  # 没有项,只为让 System 是周期的(模块 create 核对 periodic);两臂相同
    per_.setUsesPeriodicBoundaryConditions(True)
    s.addForce(per_)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.001 * u.picoseconds)
    integ.setRandomNumberSeed(1)
    c = mm.Context(s, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    c.setPositions(x0 * u.nanometer)
    integ.step(500)
    c.getState(getEnergy=True)
    per = []
    for _ in range(a.rounds):
        t = time.perf_counter()
        integ.step(a.steps)
        c.getState(getEnergy=True)
        per.append((time.perf_counter() - t) / a.steps * 1e3)
    line = {"tag": a.tag, "pid": os.getpid(), "ms_per_step": per, "median": statistics.median(per)}
    with open(os.path.join(a.out, "timing.jsonl"), "a") as fh:
        fh.write(json.dumps(line) + "\n")
    print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
