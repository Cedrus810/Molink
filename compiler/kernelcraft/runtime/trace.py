"""trace 汇总与计划层核对(03 批次 4;06 §2.7 / §3.3)。

expected_write_counts() 只从 StepIR 推(不看 lower 出的发射表):每个实例
每 step 被写几次 = IR 中以它为输出的 view 数;boot 额外一次力块(force_zero +
力类算子,positions@t+1 / forces@t+1 落位换成 @t)。执行器实际的写事件计数
(slot_writes)必须与之逐实例相等——这就是"trace 与实际执行对得上"(批次 4
验收)的判据。scratch / 静态槽不在 IR 实例里,不参与核对。

report() 产出三个开关(05 §1 execution.trace)对应的内容:timeline(执行层,
含时间)、buffer_lifetimes(计划层 liveness)、write_counts(计划 vs 实际)。
"""
from __future__ import annotations

from collections import Counter

from ..api import operators_registry as reg

_BOOT_SUB = {"positions@t+1": "positions@t", "forces@t+1": "forces@t"}


def expected_write_counts(ir, nsteps):
    per_step, boot = Counter(), Counter()
    for op in ir["operators"]:
        for v in op["outputs"]:
            per_step[v["instance"]] += 1
            if op["type"] in reg.force_block_types():
                boot[_BOOT_SUB.get(v["instance"], v["instance"])] += 1
    out = Counter()
    for k, c in per_step.items():
        out[k] += c * nsteps
    for k, c in boot.items():
        out[k] += c
    return dict(out)


def write_count_mismatches(ir, result, nsteps):
    exp = expected_write_counts(ir, nsteps)
    got = result["trace"]["slot_writes"]
    keys = set(exp) | {k for k in got if "@" in k}
    return {k: (exp.get(k, 0), got.get(k, 0)) for k in sorted(keys)
            if exp.get(k, 0) != got.get(k, 0)}


def report(ir, result, nsteps):
    ops = {o["id"]: o for o in ir["operators"]}
    tl = result["trace"]["timeline_ms"]
    timeline = []
    if tl is not None:
        for s in range(tl.shape[0]):
            for i, oid in enumerate(result["trace"]["step_ops"]):
                timeline.append({"step": s, "op_id": oid, "type": ops[oid]["type"] if oid in ops else f"fused:{oid}",
                                 "submit_ms": float(tl[s, i, 0]),
                                 "done_ms": float(tl[s, i, 1])})
    return {
        "timeline": timeline,
        "buffer_lifetimes": ir["liveness"],
        "write_counts": {
            "expected": expected_write_counts(ir, nsteps),
            "actual": {k: v for k, v in result["trace"]["slot_writes"].items() if "@" in k},
            "mismatches": write_count_mismatches(ir, result, nsteps),
        },
        "launch_counts": result["trace"]["launch_counts"],
        "sync_count": result["trace"]["sync_count"],
    }
