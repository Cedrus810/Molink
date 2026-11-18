"""KERNELCRAFT V1-7 消融(RFC §16.1 B1–B5;docs/KERNELCRAFT_V1_PLAN_DRAFT.md §4 V1-7)。

变体(融合一律用 V1-6 cost model 选出的计划 = 编译器实际产出):
  B1 unfused,普通发射 | B2 unfused + CUDA Graph | B3 融合,普通发射 | B4 融合 + Graph | B5 融合 + Graph + memory planner
负载:K0/K2/K8/K32(键 + LJ + k 个 CV)× N;负对照 S<G>(1 个 G×G 大 contact + 15 个小)、L<G>(只有 1 个大 contact)。

公平性(V1-4 教训:按运行顺序有漂移):每个负载内五个变体交错运行,第 r 次重复把顺序轮转 r 位;每次运行前记录 GPU 时钟 / 温度。
每次运行:预热 warmup 步 + 计 steps 步,报 p50 / p95 / 均值、首步与预热总墙钟;计划层:逻辑发射 / kernel 数、graph 节点、
编译各阶段耗时(build_step_ir、融合候选 + cost 选择、lowering、graph 捕获 + 实例化)、分配字节与 cudaMemGetInfo 实测差。
正确性:每个变体末态 record 与 B1 的相对差(长轨迹混沌分岔,只作量级记录;严格的身份变换在 tests/md/*_identity.py)。

可续跑:每个 (配置, N) 写一个 JSON 到 <out>/<tag>/;已存在即跳过。
用法(仓库根目录):
  PYTHONPATH=compiler <python> benchmarks/kernelcraft/ablation.py <out> --tag 181-2080ti --consts <cost 常数表> \
      [--configs K0,K2,K8,K32 --sizes 1000,4096] [--extra S256:4096,L256:4096] [--warmup 200 --steps 2000 --repeats 3]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_c0c3 import spec_for, system  # noqa: E402

from kernelcraft.analysis import cost, fusion  # noqa: E402
from kernelcraft.analysis.build import build_step_ir  # noqa: E402
from kernelcraft.backends.cuda import binding_table as bt  # noqa: E402
from kernelcraft.runtime import executor  # noqa: E402
from kernelcraft.verification import env_fingerprint  # noqa: E402

VARIANTS = {  # 名 → (融合?, graph, memory_plan)
    "B1": (False, None, False), "B2": (False, "instantiate", False), "B3": (True, None, False),
    "B4": (True, "instantiate", False), "B5": (True, "instantiate", True),
}


def gpu_state():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,"
                            "utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10).stdout.strip().split(",")
        return {"sm_mhz": float(q[0]), "mem_mhz": float(q[1]), "temp_c": float(q[2]),
                "util": float(q[3]), "power_w": float(q[4])}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def bench(lib, model, config, n_target, warmup, steps, repeats):
    n, box, x, v, m = system(n_target)
    spec = spec_for(config, n, box)
    refs = {"rmsd": x[:256] + 0.05} if config == "C3" else None
    t0 = time.perf_counter()
    ir = build_step_ir(spec)
    t_ir = time.perf_counter() - t0
    t0 = time.perf_counter()
    fp = cost.select(ir, fusion.propose(ir), model)
    t_fuse = time.perf_counter() - t0
    plans, t_lower = {}, {}
    for name, (fused, _g, _mp) in VARIANTS.items():
        t0 = time.perf_counter()
        plans[name] = executor.lower(ir, spec, m, x, v, refs=refs, fusion_plan=fp if fused else None)
        t_lower[name] = time.perf_counter() - t0
    runs = {k: [] for k in VARIANTS}
    names = list(VARIANTS)
    for r in range(repeats):
        order = names[r % len(names):] + names[:r % len(names)]
        for name in order:
            _f, graph, mp = VARIANTS[name]
            st = gpu_state()
            res = executor.run(lib, plans[name], warmup + steps, record_every=warmup + steps,
                               graph=graph, memory_plan=mp)
            w = res["trace"]["step_wall_ms"]
            runs[name].append({
                "order_pos": order.index(name), "gpu_before": st,
                "p50_ms": float(np.percentile(w[warmup:], 50)),
                "p95_ms": float(np.percentile(w[warmup:], 95)),
                "mean_ms": float(w[warmup:].mean()),
                "first_step_ms": float(w[0]), "warmup_total_ms": float(w[:warmup].sum()),
                "graph": res["trace"]["graph"], "memory": res["trace"]["memory"],
                "final_records": {k: float(a[-1]) for k, a in res["records"].items()},
            })
    out = {"config": config, "n_particles": n, "warmup_steps": warmup, "measured_steps": steps,
           "repeats": repeats, "operators": [o["type"] for o in spec["operators"]],
           "compile_s": {"build_step_ir": t_ir, "fusion_and_cost_select": t_fuse, "lower": t_lower},
           "fusion_groups": [[g["lowering"], len(g["members"])] for g in fp["accepted"]],
           "variants": {}}
    b1 = runs["B1"][0]["final_records"]
    for name, rs in runs.items():
        plan = plans[name]
        rec = rs[0]["final_records"]
        out["variants"][name] = {
            "fused": VARIANTS[name][0], "graph": VARIANTS[name][1], "memory_plan": VARIANTS[name][2],
            "logical_launches_per_step": len(plan.step),
            "kernels_per_step": executor.kernels_per_step(plan),
            "p50_ms_median": float(np.median([x["p50_ms"] for x in rs])),
            "p95_ms_median": float(np.median([x["p95_ms"] for x in rs])),
            "p50_ms_range": [min(x["p50_ms"] for x in rs), max(x["p50_ms"] for x in rs)],
            "final_record_rel_diff_vs_B1": max(
                (abs(rec[k] - b1[k]) / max(abs(b1[k]), 1e-300) for k in b1), default=0.0),
            "runs": rs,
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--consts", required=True, help="V1-6 cost model 常数表(不存在则现场标定并写到这里)")
    ap.add_argument("--configs", default="K0,K2,K8,K32")
    ap.add_argument("--sizes", default="1000,4096")
    ap.add_argument("--extra", default="S256:4096,L256:4096", help="负对照 配置:N,逗号分隔;空串 = 不跑")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--prewarm-steps", type=int, default=2000)
    a = ap.parse_args(argv)
    lib = bt.load()
    out = Path(a.out) / a.tag
    out.mkdir(parents=True, exist_ok=True)
    cpath = Path(a.consts)
    if not cpath.exists():
        cpath.write_text(json.dumps(cost.calibrate(lib), indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    model = cost.Model(json.loads(cpath.read_text(encoding="utf-8")))
    (out / "env_manifest.json").write_text(
        json.dumps(env_fingerprint.fingerprint(lib), sort_keys=True, indent=2,
                   ensure_ascii=False) + "\n", encoding="utf-8")
    work = [(c, int(s)) for s in a.sizes.split(",") for c in a.configs.split(",")]
    work += [(e.split(":")[0], int(e.split(":")[1])) for e in a.extra.split(",") if e]
    if a.prewarm_steps > 0:  # 进程内首个配置偏慢(V1-0 冒烟),先空跑丢弃
        bench(lib, model, work[0][0], work[0][1], 0, a.prewarm_steps, 1)
        print(f"prewarm {work[0]} × {a.prewarm_steps} 步(丢弃)", flush=True)
    for c, n in work:
        f = out / f"{c}_N{n}.json"
        if f.exists():
            print(f"skip {f.name}(已完成)", flush=True)
            continue
        r = bench(lib, model, c, n, a.warmup, a.steps, a.repeats)
        f.write_text(json.dumps(r, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{c} N={r['n_particles']}: " + "  ".join(
            f"{k} {vv['p50_ms_median']:.3f}" for k, vv in r["variants"].items()) + " ms", flush=True)


if __name__ == "__main__":
    main()
