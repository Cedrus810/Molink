"""在 OpenMM Context 里实测"每步附加成本"(M-D 第二段 D5 补全,docs/PLAN_2026-11-22_MD2_FOUNDATION.md)。

region_bench.decide 触发自跑时,若给了 OpenMMHarness,三个候选——KERNELCRAFT 融合 / 不融合(经 abi.module 挂进
MOLINKForce)、备选后端(调用方给的 OpenMM Force 构造函数,例如 Custom*Force)——都在同一个 Context 族里实测,
量相同:与不加 CV 的 base 配对的每步附加 µs(方法同 experiments/2026-11-22_md2_foundation/d4_verify.py:
每轮打乱顺序各跑一段,墙钟以 getState(getVelocities) 括住)。

openmm / molinkforce 只在用到时导入(KERNELCRAFT 其余部分不依赖 OpenMM)。
"""
from __future__ import annotations

import json
import os
import random
import time


class OpenMMHarness:
    """make_system():返回不含 CV 的新 System;positions / box_vectors:OpenMM 单位量;module:libkernelcraft_module.so。"""

    def __init__(self, make_system, positions, box_vectors, module, platform="CUDA", precision="mixed",
                 plan_dir=".", temperature_K=300.0, seed=20261122):
        import openmm as mm
        self.mm = mm
        self.make_system, self.positions, self.box = make_system, positions, box_vectors
        self.module, self.plan_dir = module, plan_dir
        self.platform = mm.Platform.getPlatformByName(platform)
        self.props = {"Precision": precision} if platform in ("CUDA", "OpenCL") else {}
        self.T, self.seed = temperature_K, seed

    def kernelcraft_forces(self, region, tag):
        """把一份力区域计划写成模块计划文件,返回 [MOLINKForce](全局参数取计划默认值)。"""
        import molinkforce
        from . import force_region
        os.makedirs(self.plan_dir, exist_ok=True)
        path = os.path.join(self.plan_dir, f"bench_{tag}.txt")
        force_region.write_module_plan(region, path)
        f = molinkforce.MOLINKForce("abi.module")
        f.setModuleLibrary(self.module)
        f.setModuleConfig(json.dumps({"plan_file": path}))
        for k, g in enumerate(region["globals"]):
            f.addGlobalParameter(g, next(q["default"] for q in region["params"] if q["global"] == k))
        return [f]

    def _context(self, forces):
        mm = self.mm
        import openmm.unit as u
        s = self.make_system()
        for f in forces:
            s.addForce(f)
        integ = mm.LangevinMiddleIntegrator(self.T * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(self.seed)
        c = mm.Context(s, integ, self.platform, self.props)
        c.setPeriodicBoxVectors(*self.box)
        c.setPositions(self.positions)
        c.setVelocitiesToTemperature(self.T * u.kelvin, self.seed)
        c.getState(getEnergy=True, getForces=True)
        return c

    def step_costs(self, candidates, steps=500, rounds=3, warmup=200):
        """candidates = {名字: [Force…]}(每个都是新建的 Force 对象)。返回 {名字: 每步附加 µs(各轮与 base 之差的均值)},
        另含 "_base_us"(base 每步中位数)、"_seconds"。"""
        import statistics
        t0 = time.perf_counter()
        ctxs = {"_base": self._context([])}
        for name, forces in candidates.items():
            ctxs[name] = self._context(forces)
        for c in ctxs.values():
            c.getIntegrator().step(warmup)
            c.getState(getVelocities=True)
        names = list(ctxs)
        per = {n: [] for n in names}
        rng = random.Random(self.seed)
        for _ in range(rounds):
            order = names[:]
            rng.shuffle(order)
            for n in order:
                c = ctxs[n]
                c.getState(getVelocities=True)
                t = time.perf_counter()
                c.getIntegrator().step(steps)
                c.getState(getVelocities=True)
                per[n].append((time.perf_counter() - t) / steps * 1e6)
        out = {n: statistics.mean(a - b for a, b in zip(per[n], per["_base"])) for n in names if n != "_base"}
        out["_base_us"] = statistics.median(per["_base"])
        out["_seconds"] = time.perf_counter() - t0
        del ctxs
        return out
