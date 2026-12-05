"""MACE 两臂交替计时(openmm_dev,不 import jax;冒烟级,只是 2080 Ti 上的参考值,不是 B3 正式计时)。
同一进程里各建一个 Context(cueq、naive),同一初态与速度;交替跑 100 步 Verlet 0.5 fs × ROUNDS 轮,
每轮前记录 GPU 上的计算进程(nvidia-smi),别人的作业在跑就标出来。
用法:mace_timing.py <cueq_dir> <naive_dir> <libmolink_jax_mlp.so> <out.json> [rounds]
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import openmm as mm
import openmm.unit as u

from molink.jaxmlp.force import JaxForce, ensure_neighbor_source, read_meta

CQ, NV, LIB, OUT = sys.argv[1:5]
ROUNDS = int(sys.argv[5]) if len(sys.argv) > 5 else 5
c = np.load("/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks/cfg.npz")
sym = [str(x) for x in c["cubic/sym"]]
box = c["cubic/box"]
cuda = mm.Platform.getPlatformByName("CUDA")
me = os.getpid()


def context(mdir):
    s = mm.System()
    for x in sym:
        s.addParticle({"H": 1.008, "O": 15.999}[x])
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ensure_neighbor_source(s, float(read_meta(mdir)["rcut_nm"]), periodic=True)
    s.addForce(JaxForce(mdir, module=LIB, force_group=1))
    integ = mm.VerletIntegrator(0.0005)
    ctx = mm.Context(s, integ, cuda, {"Precision": "mixed"})
    ctx.setPositions(c["cubic/pos"])
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 2026)
    integ.step(20)
    ctx.getState(getEnergy=True)
    return ctx, integ


def others():
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip().splitlines()
    return [x for x in q if x and int(x.split(",")[0]) != me]


arms = {"cueq": context(CQ), "naive": context(NV)}
log = {"cueq": [], "naive": []}
busy = []
for k in range(ROUNDS):
    for name in (("cueq", "naive") if k % 2 == 0 else ("naive", "cueq")):
        o = others()
        ctx, integ = arms[name]
        t = time.perf_counter()
        integ.step(100)
        ctx.getState(getEnergy=True)
        ms = (time.perf_counter() - t) / 100 * 1e3
        log[name].append(ms)
        busy.append({"round": k, "arm": name, "ms_per_step": ms, "other_gpu_processes": o})
        print(f"round {k} {name}: {ms:.3f} ms/step; other GPU processes: {o or 'none'}", flush=True)
res = {name: {"ms_per_step": v, "median": float(np.median(v))} for name, v in log.items()}
res["ratio_cueq_over_naive"] = res["cueq"]["median"] / res["naive"]["median"]
res["rounds"] = busy
res["jax_imported"] = "jax" in sys.modules
json.dump(res, open(OUT, "w"), indent=1)
print(f"median cueq {res['cueq']['median']:.3f}, naive {res['naive']['median']:.3f}, ratio {res['ratio_cueq_over_naive']:.3f}",
      flush=True)
