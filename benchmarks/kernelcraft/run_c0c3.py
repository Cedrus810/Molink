"""KERNELCRAFT V0 最小基准:C0–C3 × 粒子数(03 批次 6;04 §4/§5)。

**基线数字,不是加速声明**(04 §4):不加 --fuse / --graph 时就是 B1(无 fusion、无 CUDA Graph),
C0–C3 的差异只来自 CV 本身的计算量。--fuse = B3(V1-3),--graph = B2(V1-4),两者都加 = B4,再加 --plan-memory = B5(V1-5)。

配置(04 §4):C0 = 谐键 + 截断 LJ + VV;V1-0 加 CV 扫描 K0/K2/K8/K32 = 键 + LJ + k 个 CV
(distance / contact 交替,RFC V1 最小实验单元的 0/2/8/32 个 GPU-local CV);C1 = C0 + distance CV bias;
C2 = C1 + coordination(contact)bias;C3 = C2 + RMSD 观测(不施 bias)。
体系:m³ 网格(间距 0.4 nm,抖动 ±0.03,固定种子),PBC 盒边 0.4·m;键 (2k, 2k+1);
LJ ε 0.5、σ 0.32、cutoff 1.0;dt 0.002 ps;质量 12 u;速度 N(0, 0.2) nm/ps。

指标:每步墙钟(执行器内 steady_clock:首个发射前 → 每步同步返回,ms)的 p50/p95/均值,
每个 (配置, N) 跑 repeats 次独立运行(各自分配、boot、预热);逻辑发射数与实际 kernel 数/步;
计划分配的设备内存(槽表字节数;不是实测峰值);单步 timeline(GPU 事件)的逐算子时长。

可续跑:每个 (配置, N) 写一个 JSON 到 <out>/<机器标签>/;已存在即跳过。
用法(仓库根目录):
  PYTHONPATH=compiler <python> benchmarks/kernelcraft/run_c0c3.py <out> --tag 181-2080ti \
      [--sizes 1000,4096,10648] [--configs C0,C1,C2,C3 | K0,K2,K8,K32] [--warmup 200] [--steps 2000] [--repeats 3]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler"))

from kernelcraft.backends.cuda import binding_table as bt  # noqa: E402
from kernelcraft.runtime import executor, session  # noqa: E402
from kernelcraft.verification import env_fingerprint  # noqa: E402

CONFIGS = ("C0", "C1", "C2", "C3")


def system(n_target, seed=6):
    m = int(round(n_target ** (1.0 / 3.0)))
    n = m ** 3
    rng = np.random.default_rng(seed)
    g = np.arange(m) * 0.4
    x = np.array([[a, b, c] for a in g for b in g for c in g], dtype=np.float64)
    x += rng.uniform(-0.03, 0.03, size=x.shape)
    v = rng.normal(0.0, 0.2, size=x.shape)
    return n, 0.4 * m, x, v, np.full(n, 12.0)


def spec_for(config, n, box):
    def op(name, type_, kind, params, force=True):
        o = {"name": name, "type": type_, "kind": kind, "params": params,
             "inputs": [{"buffer": "positions", "epoch": "t"}], "outputs": []}
        if force:
            o["outputs"] = [{"buffer": "forces", "epoch": "t", "mode": "atomic_add"}]
        return o

    ops = [op("bond", "harmonic_bond", "force_provider", {"k": 1000.0, "r0": 0.4}),
           op("lj", "lj_cutoff", "force_provider",
              {"epsilon": 0.5, "sigma": 0.32, "cutoff": 1.0})]
    if config[0] in "SL" and config[1:].isdigit():  # V1-6/V1-7 负对照:只有键 + contact
        # S<G>:1 个 G×G 大 contact + 15 个 8×8 小 contact;L<G>:只有 1 个 G×G 大 contact
        g = int(config[1:])
        ops = [ops[0]]
        if config[0] == "S":
            for c in range(15):
                ops.append(op(f"cs{c}", "cv_contact_bias", "force_provider",
                              {"group_a": {"indices": list(range(16 * c, 16 * c + 8))},
                               "group_b": {"indices": list(range(16 * c + 8, 16 * c + 16))},
                               "r0": 0.5, "p": 6, "k": 1.0, "c0": 2.0}))
        ops.append(op("cbig", "cv_contact_bias", "force_provider",
                      {"group_a": {"indices": list(range(g))},
                       "group_b": {"indices": list(range(n - g, n))},
                       "r0": 0.5, "p": 6, "k": 1.0, "c0": 2.0}))
        k = -1
    elif config.startswith("K"):  # V1-0 CV 扫描:键 + LJ + k 个 CV(distance / contact 交替)
        for c in range(int(config[1:])):
            if c % 2 == 0:
                i = (37 * c) % n
                j = (i + n // 2 + c) % n
                ops.append(op(f"cvd{c}", "cv_distance_bias", "force_provider",
                              {"i": i, "j": j if j != i else (i + 1) % n,
                               "k": 10.0, "d0": 1.0}))
            else:
                a0 = (64 * c) % (n - 16)
                ops.append(op(f"cvc{c}", "cv_contact_bias", "force_provider",
                              {"group_a": {"indices": list(range(a0, a0 + 8))},
                               "group_b": {"indices": list(range(a0 + 8, a0 + 16))},
                               "r0": 0.5, "p": 6, "k": 1.0, "c0": 2.0}))
        k = -1
    else:
        k = CONFIGS.index(config)
    if k >= 1:
        ops.append(op("cv_d", "cv_distance_bias", "force_provider",
                      {"i": 0, "j": n // 2, "k": 10.0, "d0": 1.0}))
    if k >= 2:
        ops.append(op("cv_c", "cv_contact_bias", "force_provider",
                      {"group_a": {"indices": list(range(32))},
                       "group_b": {"indices": list(range(32, 288))},
                       "r0": 0.5, "p": 6, "k": 1.0, "c0": 10.0}))
    if k >= 3:
        ops.append(op("rmsd", "rmsd_observer", "observer",
                      {"group": {"indices": list(range(256))}, "ref_file": "ref.npy"},
                      force=False))
    return {
        "schema_version": "0",
        "run_identity": {"run_id": f"kc-v0-bench-{config}-n{n}"},
        "system": {"n_particles": n, "pbc": True, "box": [box] * 3,
                   "topology": {"bonds": [[i, i + 1] for i in range(0, n - 1, 2)],
                                "exclusions": "1-2"},
                   "masses": {"file": "masses.npy"},
                   "initial_state": {"file": "state_step0.npz"}},
        "contract": {"units": {"length": "nm", "energy": "kJ/mol", "time": "ps"},
                     "precision": {"policy": "float64"},
                     "operators_declared": [o["name"] for o in ops]},
        "operators": ops,
        "integrator": {"type": "velocity_verlet", "dt_ps": 0.002},
        "execution": {"trace": {t: True for t in ("dot", "json_ir", "timeline",
                                                  "buffer_lifetimes", "write_counts")},
                      "determinism_level": "run_to_run"},
        "validation": {"oracle": ["cpu_fp64"], "nve_steps": 1000,
                       "tolerance_policy": {"path": "tolerance/kernelcraft-v0/base.json",
                                            "version": "0.1.0"},
                       "compare_intermediates": True},
    }


def bench_one(lib, config, n_target, warmup, steps, repeats, plan_dir=None, fuse=False,
              graph=None, memory_plan=False, cost_consts=None):
    n, box, x, v, masses = system(n_target)
    spec = spec_for(config, n, box)
    refs = {"rmsd": x[:256] + 0.05} if config == "C3" else None
    # 第一次重复按 spec 驱动(U2):按 execution.trace 开关落盘 IR/DOT/trace 报告
    first = session.run_spec(lib, spec, masses, x, v, nsteps=warmup + steps,
                             record_every=warmup + steps, refs=refs, out_dir=plan_dir,
                             fuse=fuse, graph=graph, memory_plan=memory_plan,
                             cost_consts=cost_consts)
    ir, plan = first["ir"], first["plan"]
    ops = {o["id"]: o for o in ir["operators"]}
    types = [ops[oid]["type"] if oid in ops else plan.fused[oid]["symbol"]
             for oid, _ in plan.step]
    reps = []
    for r in range(repeats):
        res = first["result"] if r == 0 else executor.run(
            lib, plan, warmup + steps, record_every=warmup + steps, trace_steps=1, graph=graph,
            memory_plan=memory_plan)
        w = res["trace"]["step_wall_ms"][warmup:]
        tl = res["trace"]["timeline_ms"]  # graph 模式为 None(无逐 kernel 事件)
        reps.append({"p50_ms": float(np.percentile(w, 50)),
                     "p95_ms": float(np.percentile(w, 95)),
                     "mean_ms": float(w.mean()),
                     # 前 warmup 步(含首步)的墙钟,算 warm-up 成本用(RFC V1 验收:warm-up 计入)
                     "first_step_ms": float(res["trace"]["step_wall_ms"][0]),
                     "warmup_total_ms": float(res["trace"]["step_wall_ms"][:warmup].sum()),
                     "graph": res["trace"]["graph"],
                     "memory": res["trace"]["memory"],
                     "op_gpu_ms_step0": None if tl is None else
                     {f"{oid}:{t}": float(tl[0][i, 1] - tl[0][i, 0])
                      for i, ((oid, _), t) in enumerate(zip(plan.step, types))}})
    return {
        "config": config, "n_particles": n, "box_nm": box,
        "operators": [o["type"] for o in spec["operators"]],
        "warmup_steps": warmup, "measured_steps": steps, "repeats": repeats,
        "logical_launches_per_step": len(plan.step),
        "kernel_launches_per_step": int(sum(
            (bt.KERNELS_PER_FUSED if t in bt.KERNELS_PER_FUSED else bt.KERNELS_PER_LAUNCH)[t]
            for t in types)),
        "fused": bool(fuse),
        "graph": graph,
        "memory_plan": bool(memory_plan),
        "cost_model": cost_consts is not None,
        "graph_kernel_nodes_expected": int(first["result"]["trace"]["kernels_per_step"]),
        "fusion_groups": [[g["kind"], g["types"][0], len(g["members"]), g["lowering"]]
                          for g in (first["fusion_plan"] or {}).get("accepted", [])],
        "planned_device_bytes": int(sum(nb for i, nb in enumerate(plan.slot_nbytes)
                                        if i not in plan.slot_view)),
        "runs": reps,
        "p50_ms_median_over_repeats": float(np.median([r["p50_ms"] for r in reps])),
        "p95_ms_median_over_repeats": float(np.median([r["p95_ms"] for r in reps])),
        "p50_ms_range": [min(r["p50_ms"] for r in reps), max(r["p50_ms"] for r in reps)],
        "note": "B1/B2/B3/B4 对照组之一;单独一组数字不是加速声明",
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sizes", default="1000,4096,10648")
    ap.add_argument("--configs", default="C0,C1,C2,C3")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--prewarm-steps", type=int, default=0,
                    help="正式计时前用第一个配置空跑这么多步(结果丢弃),让 GPU 时钟先上来")
    ap.add_argument("--fuse", action="store_true",
                    help="V1-3:按融合计划发射(结果写到 <tag>-fused/)")
    ap.add_argument("--plan-memory", action="store_true",
                    help="V1-5:arena 内存计划(结果目录加 -mem 后缀;与 --fuse --graph 合用 = B5)")
    ap.add_argument("--cost", default=None, metavar="CONSTS_JSON",
                    help="V1-6:按 cost model(标定常数表)选择融合计划;需要 --fuse;结果目录加 -cost 后缀")
    ap.add_argument("--graph", choices=("instantiate", "update"), default=None,
                    help="V1-4:CUDA Graph replay(结果目录加 -graph / -graphupd 后缀)")
    a = ap.parse_args(argv)
    lib = bt.load()
    sfx = {None: "", "instantiate": "-graph", "update": "-graphupd"}[a.graph]
    out = Path(a.out) / (a.tag + ("-fused" if a.fuse else "") + sfx +
                         ("-mem" if a.plan_memory else "") + ("-cost" if a.cost else ""))
    cconsts = json.loads(Path(a.cost).read_text(encoding="utf-8")) if a.cost else None
    if cconsts is not None and not a.fuse:
        ap.error("--cost 需要 --fuse")
    out.mkdir(parents=True, exist_ok=True)
    (out / "env_manifest.json").write_text(
        json.dumps(env_fingerprint.fingerprint(lib), sort_keys=True, indent=2,
                   ensure_ascii=False) + "\n", encoding="utf-8")
    if a.prewarm_steps > 0:  # V1-3 冒烟发现:进程内第一个配置偏慢(时钟爬升,未核实),先空跑
        c0, n0 = a.configs.split(",")[0], int(a.sizes.split(",")[0])
        bench_one(lib, c0, n0, 0, a.prewarm_steps, 1, plan_dir=None, fuse=a.fuse,
                  graph=a.graph, memory_plan=a.plan_memory, cost_consts=cconsts)
        print(f"prewarm {c0} N={n0} × {a.prewarm_steps} 步(丢弃)", flush=True)
    for n in (int(s) for s in a.sizes.split(",")):
        for c in a.configs.split(","):
            f = out / f"{c}_N{n}.json"
            if f.exists():
                print(f"skip {f.name}(已完成)", flush=True)
                continue
            r = bench_one(lib, c, n, a.warmup, a.steps, a.repeats,
                          plan_dir=out / "plans" / f"{c}_N{n}", fuse=a.fuse, graph=a.graph,
                          memory_plan=a.plan_memory, cost_consts=cconsts)
            f.write_text(json.dumps(r, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
            print(f"{c} N={r['n_particles']}: p50 {r['p50_ms_median_over_repeats']:.3f} ms "
                  f"p95 {r['p95_ms_median_over_repeats']:.3f} ms", flush=True)


if __name__ == "__main__":
    main()
