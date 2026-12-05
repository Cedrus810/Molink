"""三臂计时(fulda 5090),协议同 A4 / DHFR md_perf.py:每臂一个 Context,同一初态与速度;预热 500 步;
10 轮 × 2000 步 Verlet 0.5 fs NVE(CUDA mixed),每轮随机打乱臂的顺序;以 cueq 为配对基准,
每轮算 arm / cueq 的比值与差,bootstrap(10000 次,种子 2026)给 95% 区间。每段前记录 GPU 上的其他计算进程。
同步用 getState(getPositions=True)(不额外求力)。
用法:perf_mace.py <cueq_dir> <naive_dir> <lib> <out.json> [arms=cueq,naive,torch,torch_cueq] [rounds=10] [steps=2000] [warmup=500]
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import openmm as mm
import openmm.unit as u

import arms

CQ, NV, LIB, OUT = sys.argv[1:5]
ARMS = (sys.argv[5] if len(sys.argv) > 5 else "cueq,naive,torch,torch_cueq").split(",")
ROUNDS = int(sys.argv[6]) if len(sys.argv) > 6 else 10
STEPS = int(sys.argv[7]) if len(sys.argv) > 7 else 2000
WARM = int(sys.argv[8]) if len(sys.argv) > 8 else 500
me = os.getpid()
dirs = {"cueq": CQ, "naive": NV, "torch": None, "torch_cueq": None}


def others():
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip().splitlines()
    return [x for x in q if x and int(x.split(",")[0]) != me]


ctxs, setup = {}, {}
for a in ARMS:  # JAX 臂先建(torch 后 import)
    t = time.perf_counter()
    integ = mm.VerletIntegrator(0.0005)
    ctx = arms.context(a, integ, dirs[a], LIB)
    ctx.setPositions(arms.CONFS["cubic"])
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 2026)
    integ.step(WARM)
    ctx.getState(getPositions=True)
    setup[a] = time.perf_counter() - t
    ctxs[a] = (ctx, integ)
    print(f"{a}: Context + {WARM} warm-up steps {setup[a]:.1f} s", flush=True)

rng = np.random.default_rng(2026)
log = {a: [] for a in ARMS}
rounds = []
for k in range(ROUNDS):
    order = list(rng.permutation(ARMS))
    for a in order:
        o = others()
        ctx, integ = ctxs[a]
        t = time.perf_counter()
        integ.step(STEPS)
        ctx.getState(getPositions=True)
        ms = (time.perf_counter() - t) / STEPS * 1e3
        log[a].append(ms)
        rounds.append({"round": k, "arm": a, "ms_per_step": ms, "other_gpu_processes": o})
        print(f"round {k} {a}: {ms:.4f} ms/step; others: {o or 'none'}", flush=True)

res = {"protocol": {"rounds": ROUNDS, "steps": STEPS, "warmup": WARM, "integrator": "Verlet 0.5 fs NVE", "precision": "mixed"},
       "setup_s": setup, "arms": {}, "paired_vs_cueq": {}, "rounds": rounds,
       "jax_imported": "jax" in sys.modules}
for a in ARMS:
    v = np.asarray(log[a])
    res["arms"][a] = {"ms_per_step": v.tolist(), "median": float(np.median(v)), "mean": float(v.mean())}
boot = np.random.default_rng(2026)
for a in ARMS:
    if a == "cueq" or "cueq" not in ARMS:
        continue
    r = np.asarray(log[a]) / np.asarray(log["cueq"])
    d = np.asarray(log[a]) - np.asarray(log["cueq"])
    idx = boot.integers(0, ROUNDS, (10000, ROUNDS))
    rm, dm = r[idx].mean(1), d[idx].mean(1)
    res["paired_vs_cueq"][a] = {"ratio_mean": float(r.mean()), "ratio_ci95": np.percentile(rm, [2.5, 97.5]).tolist(),
                                "diff_ms_mean": float(d.mean()), "diff_ms_ci95": np.percentile(dm, [2.5, 97.5]).tolist()}
    print(f"{a} / cueq: ratio {r.mean():.3f} [{res['paired_vs_cueq'][a]['ratio_ci95'][0]:.3f}, "
          f"{res['paired_vs_cueq'][a]['ratio_ci95'][1]:.3f}], diff {d.mean():.3f} ms/step", flush=True)
json.dump(res, open(OUT, "w"), indent=1)
print("medians:", {a: round(res['arms'][a]['median'], 4) for a in ARMS}, flush=True)
