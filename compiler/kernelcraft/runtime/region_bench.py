"""力区域计时(M-D 第二段 D4 / D5,docs/PLAN_2026-11-22_MD2_FOUNDATION.md)。

- time_region:一份力区域计划常驻 GPU,背靠背发射 reps 次、只在末尾同步一次,返回每次的 µs(中位数与各轮)。
  这与模块里每步一次 kc_exec_forces、不同步 host 的用法同形(设计稿 §3.2)。
- empty_region:只有 force_zero + energy_reduce 的空力区域(前端要求至少一个算子:导出 1 个 distance 的区域
  再去掉那一条发射;energy_reduce 照读那一个能量分量槽,值不用)。
- calibrate_region:空区域在若干 N 上的计时 → KERNELCRAFT 路径固定开销的分段线性常数(cost.Model.region_fixed)。
  abi.module 的 gather / scatter、float↔double 转换在 KERNELCRAFT 之外(模块里),不在这里测,由调用方当常数给
  (cost.choose_backend 的 module_overhead_us)。
"""
from __future__ import annotations

import copy
import statistics
import time

import numpy as np

from . import force_region

REGION_N = (1000, 4096, 23558, 65536, 262144)  # 23558 = DHFR(JAC)原子数


def time_region(lib, region, positions=None, box=None, reps=2000, rounds=5, warmup=200):
    """返回 {"median_us", "rounds_us", "reps", "rounds"}:每轮背靠背 reps 次发射后同步,µs/次。"""
    n = region["n_atoms"]
    rng = np.random.default_rng(20261122)
    if box is None and region["pbc"]:
        box = np.full(3, max(3.0, round((n / 100.0) ** (1 / 3), 3)))
    x = positions if positions is not None else rng.random((n, 3)) * (box if box is not None else 3.0)
    pr = force_region.Prepared(lib, region)
    try:
        pr.set_inputs(x, box)
        for _ in range(warmup):
            pr.launch()
        lib.call("kc_sync")
        per = []
        for _ in range(rounds):
            t0 = time.perf_counter()
            for _ in range(reps):
                pr.launch()
            lib.call("kc_sync")
            per.append((time.perf_counter() - t0) / reps * 1e6)
        return {"median_us": statistics.median(per), "rounds_us": per, "reps": reps, "rounds": rounds}
    finally:
        pr.close()


def _one_distance_spec(n):
    from ..verification import systems
    spec, *_ = systems.cv_md_system(1, 0)
    spec["operators"] = [o for o in spec["operators"] if o["type"] == "cv_distance_bias"]
    spec["contract"]["operators_declared"] = [o["name"] for o in spec["operators"]]
    spec["system"]["n_particles"] = int(n)
    if spec["system"]["pbc"]:
        spec["system"]["box"] = [max(3.0, round((n / 100.0) ** (1 / 3), 3))] * 3
    return spec


def empty_region(n):
    r = force_region.export(copy.deepcopy(_one_distance_spec(n)), fuse=False)
    keep = [d for d in r["launches"] if d["op_name"] in ("force_zero", "energy_reduce")]
    assert [d["op_name"] for d in keep] == ["force_zero", "energy_reduce"], [d["op_name"] for d in r["launches"]]
    # energy_reduce 读的能量分量槽原本由 distance 写;去掉 distance 后改成静态 0,能量恒为 0(进 OpenMM 时不读到垃圾值)
    slots = copy.deepcopy(r["slots"])
    s = keep[1]["slots"][1]
    while slots[s]["role"] == "view":
        s = slots[s]["parent"]
    if slots[s]["role"] == "scratch":
        slots[s] = dict(slots[s], role="static", dtype="float64", data=[0.0] * (slots[s]["nbytes"] // 8))
    return dict(r, launches=keep, slots=slots, params=[], globals=[])


def calibrate_region(lib, ns=REGION_N, reps=2000, rounds=5):
    """{"points": [[n, µs]…], "raw": {n: rounds_us}}(cost.Model 读 consts["region"])。"""
    pts, raw = [], {}
    for n in ns:
        t = time_region(lib, empty_region(n), reps=reps, rounds=rounds)
        pts.append([int(n), t["median_us"]])
        raw[str(int(n))] = t["rounds_us"]
    return {"points": pts, "raw": raw, "reps": reps, "rounds": rounds,
            "what": "force_zero + energy_reduce 经 kc_exec_forces 背靠背发射,µs/次(不含模块的 gather/scatter 与转换)"}


# ---------------------------------------------------------------------------
# D5:信息不够就自己跑 benchmark,按实测选,并报告(用户 2026-11-20:"信息不够实在不行 加一个 自己的 benchmark 环节
# 然后告诉你")。
# ---------------------------------------------------------------------------

def calibration_error(consts):
    """标定误差:常数表里各 kernel 检验点(不参与拟合)的最大 |相对误差|;没有检验点时 None。"""
    errs = [abs(c["rel_err"]) for k in (consts or {}).get("kernels", {}).values() for c in k.get("check", [])]
    return max(errs) if errs else None


def needs_benchmark(choice, consts):
    """返回触发原因列表(空 = 按模型选即可):预测不完整;标定误差未知;最优与次优的预测差小于标定误差。"""
    why = list(choice["missing"])
    err = calibration_error(consts)
    vals = sorted(choice["options_us"].values())
    if err is None:
        why.append("标定误差未知(常数表没有检验点)")
    elif len(vals) > 1 and vals[0] > 0 and (vals[1] - vals[0]) / vals[0] < err:
        why.append(f"最优与次优预测只差 {(vals[1] - vals[0]) / vals[0]:.1%},小于标定误差 {err:.1%}")
    return why


def decide(lib, spec, consts, alternatives=None, module_overhead_us=0.0, measure_alternatives=None,
           budget_s=1.0, force_benchmark=False, harness=None, alternative_forces=None, openmm_steps=500,
           openmm_rounds=3, **export_kw):
    """导出融合 / 不融合两份力区域计划,按 cost.choose_backend 预测;信息不够(needs_benchmark)或 force_benchmark 时
    在当前 GPU 上把 KERNELCRAFT 的两份计划各短跑一段(每份最多 budget_s / 2 秒),按实测(加 module_overhead_us)选。
    measure_alternatives = {名字: callable() → µs}:备选后端的实测入口(例如在 OpenMM Context 里计时);没给的备选只有
    给定数值,报告里标"给定,未实测"。
    harness(runtime/openmm_bench.OpenMMHarness)+ alternative_forces = {名字: callable() → [Force…]}:自跑时三个候选
    都在 OpenMM Context 里实测每步附加 µs(同一个量;KERNELCRAFT 经模块挂进 MOLINKForce,不再加 module_overhead_us),
    报告里标"OpenMM 实测"。没给 harness 时按上面的 kc_exec_forces 计时 + module_overhead_us。
    返回 (region | None, decision):选中 KERNELCRAFT 时 region 是选中的计划,decision 同时写进
    region["explain"]["decision"] 与 region["explain_lines"](write_module_plan 写进计划文件,模块 create 时打印);
    选中备选后端时 region 为 None。"""
    alternatives = dict(alternatives or {})
    t_start = time.perf_counter()
    fused = force_region.export(copy.deepcopy(spec), fuse=True, cost_consts=consts, alternatives=alternatives,
                                module_overhead_us=module_overhead_us, **export_kw)
    unfused = force_region.export(copy.deepcopy(spec), fuse=False, **export_kw)
    choice = fused["explain"]["backend_choice"]
    trig = needs_benchmark(choice, consts)
    if force_benchmark:
        trig.append("调用方要求实测(force_benchmark)")
    cand = {"kernelcraft:fused": fused, "kernelcraft:unfused": unfused}
    dec = {"mode": "model", "trigger": trig, "predicted_us": choice["options_us"], "measured_us": {},
           "alternatives_source": {}, "chosen": choice["chosen"], "why": choice["why"]}
    if trig and harness is not None:
        forces = {name: harness.kernelcraft_forces(r, name.split(":")[1]) for name, r in cand.items()}
        for name, fn in (alternative_forces or {}).items():
            forces[name] = list(fn())
        got = harness.step_costs(forces, steps=openmm_steps, rounds=openmm_rounds)
        meas = {k: v for k, v in got.items() if not k.startswith("_")}
        for name in meas:
            dec["alternatives_source"][name] = "OpenMM 实测"
        for name, v in alternatives.items():
            if name not in meas:
                meas[name] = float(v(None) if callable(v) else v)
                dec["alternatives_source"][name] = "给定,未实测"
        best = min(sorted(meas.items()), key=lambda kv: kv[1])
        dec.update(mode="benchmark", measured_us=dict(sorted(meas.items())), chosen=best[0],
                   measured_in="openmm_context", openmm_base_us=got["_base_us"], openmm_bench_s=got["_seconds"],
                   why=f"OpenMM 实测最快:{best[0]} {best[1]:.1f} µs/步;" + "、".join(
                       f"{k} {v:.1f}" for k, v in sorted(meas.items()) if k != best[0]))
    elif trig:
        meas = {}
        for name, r in cand.items():
            probe = time_region(lib, r, reps=50, rounds=1, warmup=10)["median_us"]
            reps = int(max(20, min(2000, (budget_s / 2) / 3 / max(probe * 1e-6, 1e-7))))
            t = time_region(lib, r, reps=reps, rounds=3, warmup=20)
            meas[name] = t["median_us"] + float(module_overhead_us)
        for name, v in alternatives.items():
            fn = (measure_alternatives or {}).get(name)
            if fn is not None:
                meas[name] = float(fn())
                dec["alternatives_source"][name] = "实测"
            else:
                meas[name] = float(v(None) if callable(v) else v)
                dec["alternatives_source"][name] = "给定,未实测"
        best = min(sorted(meas.items()), key=lambda kv: kv[1])
        dec.update(mode="benchmark", measured_us=dict(sorted(meas.items())), chosen=best[0],
                   why=f"实测最快:{best[0]} {best[1]:.1f} µs;" + "、".join(
                       f"{k} {v:.1f}" for k, v in sorted(meas.items()) if k != best[0]))
    dec["decide_s"] = time.perf_counter() - t_start
    lines = [f"backend decision ({dec['mode']}): {dec['chosen']}",
             "predicted us: " + ", ".join(f"{k}={v:.2f}" for k, v in dec["predicted_us"].items())]
    if dec["mode"] == "benchmark":
        lines.append("benchmark triggered by: " + " | ".join(trig))
        where = "per step in OpenMM" if dec.get("measured_in") == "openmm_context" else "kc_exec_forces + module overhead"
        lines.append(f"measured us ({where}): " + ", ".join(
            f"{k}={v:.2f}{' (' + dec['alternatives_source'][k] + ')' if k in dec['alternatives_source'] else ''}"
            for k, v in dec["measured_us"].items()))
    lines.append(f"decide took {dec['decide_s']:.2f} s")
    region = cand.get(dec["chosen"])
    if region is not None:
        region["explain"]["decision"] = dec
        region["explain_lines"] = lines
    return region, dec
