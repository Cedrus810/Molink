"""trace 报告文本化(03 批次 4:timeline / buffer_lifetimes / write_counts)。

用法(Python):print(trace_print.format_report(trace.report(ir, result, nsteps)))
timeline 含时间,属执行层工件(06 §0),不进计划层 golden。
"""
from __future__ import annotations


def format_report(rep):
    lines = ["== timeline(相对 step 起点,ms;单 stream,序 = topo 全序)"]
    for r in rep["timeline"]:
        lines.append(f"  step {r['step']:3d}  {r['op_id']}  {r['type']:18s} "
                     f"{r['submit_ms']:9.4f} → {r['done_ms']:9.4f}")
    lines.append("== buffer_lifetimes(计划层 liveness:topo 序位 [def, last_use])")
    for inst, e in sorted(rep["buffer_lifetimes"].items()):
        tag = " carried_in" if e.get("carried_in") else ""
        lines.append(f"  {inst:28s} [{e['def']}, {e['last_use']}] "
                     f"{e['lifetime_class']}{tag}")
    lines.append("== write_counts(计划 / 实际)")
    exp, act = rep["write_counts"]["expected"], rep["write_counts"]["actual"]
    for k in sorted(set(exp) | set(act)):
        mark = "" if exp.get(k, 0) == act.get(k, 0) else "   ← 不一致"
        lines.append(f"  {k:28s} {exp.get(k, 0):6d} / {act.get(k, 0):6d}{mark}")
    lines.append(f"== 同步边界 {rep['sync_count']} 次;每条发射次数 "
                 f"{sorted(set(rep['launch_counts'].values()))}")
    return "\n".join(lines)
